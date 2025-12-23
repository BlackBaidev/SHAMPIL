import torch
import torch.nn as nn
import numpy as np
from torch import Tensor
import math
from torch.autograd import Variable
import torch.nn.functional as F
from torch.nn import Conv2d

class HimGCN(nn.Module):
    def __init__(self, input_dim, output_dim, cheb_k, embed_dim, meta_axis=None):
        super().__init__()
        self.cheb_k = cheb_k
        self.meta_axis = meta_axis.upper() if meta_axis else None

        if meta_axis:
            self.weights_pool = nn.init.xavier_normal_(
                nn.Parameter(
                    torch.FloatTensor(embed_dim, cheb_k * input_dim, output_dim)
                )
            )
            self.bias_pool = nn.init.xavier_normal_(
                nn.Parameter(torch.FloatTensor(embed_dim, output_dim))
            )
        else:
            self.weights = nn.init.xavier_normal_(
                nn.Parameter(torch.FloatTensor(cheb_k * input_dim, output_dim))
            )
            self.bias = nn.init.constant_(
                nn.Parameter(torch.FloatTensor(output_dim)), val=0
            )

    def forward(self, x, support, embeddings):
        x_g = []

        if support.dim() == 2:
            graph_list = [torch.eye(support.shape[0]).to(support.device), support]
            for k in range(2, self.cheb_k):
                graph_list.append(
                    torch.matmul(2 * support, graph_list[-1]) - graph_list[-2]
                )
            for graph in graph_list:
                x_g.append(torch.einsum("nm,bmc->bnc", graph, x))
        elif support.dim() == 3:
            graph_list = [
                torch.eye(support.shape[1])
                .repeat(support.shape[0], 1, 1)
                .to(support.device),
                support,
            ]
            for k in range(2, self.cheb_k):
                graph_list.append(
                    torch.matmul(2 * support, graph_list[-1]) - graph_list[-2]
                )
            for graph in graph_list:
                x_g.append(torch.einsum("bnm,bmc->bnc", graph, x))
        x_g = torch.cat(x_g, dim=-1)

        if self.meta_axis:
            if self.meta_axis == "T":
                weights = torch.einsum(
                    "bd,dio->bio", embeddings, self.weights_pool
                )  # B, cheb_k*in_dim, out_dim
                bias = torch.matmul(embeddings, self.bias_pool)  # B, out_dim
                x_gconv = (
                    torch.einsum("bni,bio->bno", x_g, weights) + bias[:, None, :]
                )  # B, N, out_dim
            elif self.meta_axis == "S":
                weights = torch.einsum(
                    "nd,dio->nio", embeddings, self.weights_pool
                )  # N, cheb_k*in_dim, out_dim
                bias = torch.matmul(embeddings, self.bias_pool)
                x_gconv = (
                    torch.einsum("bni,nio->bno", x_g, weights) + bias
                )  # B, N, out_dim
            elif self.meta_axis == "ST":
                weights = torch.einsum(
                    "bnd,dio->bnio", embeddings, self.weights_pool
                )  # B, N, cheb_k*in_dim, out_dim
                bias = torch.einsum("bnd,do->bno", embeddings, self.bias_pool)
                x_gconv = (
                    torch.einsum("bni,bnio->bno", x_g, weights) + bias
                )  # B, N, out_dim

        else:
            x_gconv = torch.einsum("bni,io->bno", x_g, self.weights) + self.bias

        return x_gconv


class HimGCRU(nn.Module):
    def __init__(
        self, num_nodes, input_dim, output_dim, cheb_k, embed_dim, meta_axis="S"
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = output_dim
        self.gate = HimGCN(
            input_dim + self.hidden_dim, 2 * output_dim, cheb_k, embed_dim, meta_axis
        )
        self.update = HimGCN(
            input_dim + self.hidden_dim, output_dim, cheb_k, embed_dim, meta_axis
        )

    def forward(self, x, state, support, embeddings):
        # x: B, N, input_dim
        # state: B, N, hidden_dim
        input_and_state = torch.cat((x, state), dim=-1)
        z_r = torch.sigmoid(self.gate(input_and_state, support, embeddings))
        z, r = torch.split(z_r, self.hidden_dim, dim=-1)
        candidate = torch.cat((x, z * state), dim=-1)
        hc = torch.tanh(self.update(candidate, support, embeddings))
        h = r * state + (1 - r) * hc
        return h

    def init_hidden_state(self, batch_size):
        return torch.zeros(batch_size, self.num_nodes, self.hidden_dim)


class HimEncoder(nn.Module):
    def __init__(
        self,
        num_nodes,
        input_dim,
        output_dim,
        cheb_k,
        num_layers,
        embed_dim,
        meta_axis="S",
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.num_layers = num_layers
        self.cells = nn.ModuleList(
            [HimGCRU(num_nodes, input_dim, output_dim, cheb_k, embed_dim, meta_axis)]
            + [
                HimGCRU(num_nodes, output_dim, output_dim, cheb_k, embed_dim, meta_axis)
                for _ in range(1, num_layers)
            ]
        )

    def forward(self, x, support, embeddings):
        batch_size = x.shape[0]
        in_steps = x.shape[1]

        current_input = x
        output_hidden = []
        for cell in self.cells:
            state = cell.init_hidden_state(batch_size).to(x.device)
            inner_states = []
            for t in range(in_steps):
                state = cell(current_input[:, t, :, :], state, support, embeddings)
                inner_states.append(state)
            output_hidden.append(state)
            current_input = torch.stack(inner_states, dim=1)
        return current_input, output_hidden

class HimDecoder(nn.Module):
    def __init__(
        self,
        num_nodes,
        input_dim,
        output_dim,
        cheb_k,
        num_layers,
        embed_dim,
        meta_axis="ST",
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.num_layers = num_layers
        self.cells = nn.ModuleList(
            [HimGCRU(num_nodes, input_dim, output_dim, cheb_k, embed_dim, meta_axis)]
            + [
                HimGCRU(num_nodes, output_dim, output_dim, cheb_k, embed_dim, meta_axis)
                for _ in range(1, num_layers)
            ]
        )

    def forward(self, xt, init_state, support, embeddings):

        current_input = xt
        output_hidden = []
        for i in range(self.num_layers):
            state = self.cells[i](current_input, init_state[i], support, embeddings)
            output_hidden.append(state)
            current_input = state
        return current_input, output_hidden


class fc(nn.Module):
    def __init__(self, num_of_input, num_of_output, bias=True):
        super(fc, self).__init__()
        self.bias = bias
        self.weight = nn.Parameter(Tensor(num_of_input, num_of_output))
        if bias == True:
            self.bias = nn.Parameter(Tensor(1, num_of_output))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.xavier_normal_(self.weight, gain=0.0003)
        if self.bias is not None:
            torch.nn.init.normal_(self.bias)

    def forward(self, data):
        return torch.matmul(data, self.weight) + self.bias


def nconv1(x, A):
    return torch.einsum('bcnt,nm->bcmt', (x, A)).contiguous()

class Diffusion_GCN(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=2, order=1):
        super().__init__()
        c_in = (order * support_len + 1) * c_in
        self.conv = Conv2d(c_in, c_out, (1, 1), padding=(
            0, 0), stride=(1, 1), bias=True)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support: list):
        out = [x]
        for a in support:
            x1 = nconv1(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = nconv1(x1, a)
                out.append(x2)
                x1 = x2
        h = torch.cat(out, dim=1)
        h = self.conv(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


def sample_gumbel(device, shape, eps=1e-20):
    U = torch.rand(shape).to(device)
    return -torch.autograd.Variable(torch.log(-torch.log(U + eps) + eps))


def gumbel_softmax_sample(device, logits, temperature, eps=1e-10):
    sample = sample_gumbel(device, logits.size(), eps=eps)
    y = logits + sample
    return F.softmax(y / temperature, dim=-1)


def gumbel_softmax(device, logits, temperature, hard=False, eps=1e-10):
    y_soft = gumbel_softmax_sample(
        device, logits, temperature=temperature, eps=eps)
    if hard:
        shape = logits.size()
        _, k = y_soft.data.max(-1)
        y_hard = torch.zeros(*shape).to(device)
        y_hard = y_hard.zero_().scatter_(-1, k.view(shape[:-1] + (1,)), 1.0)
        y = torch.autograd.Variable(y_hard - y_soft.data) + y_soft
    else:
        y = y_soft
    return y


class Graph_Generator(nn.Module):
    def __init__(self, device, channels, num_nodes, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        self.node = num_nodes
        self.device = device
        self.fc0 = nn.Linear(channels, num_nodes)
        self.fc1 = nn.Linear(num_nodes, 2 * num_nodes)
        self.fc2 = nn.Linear(2 * num_nodes, num_nodes)
        self.diffusion_conv = Diffusion_GCN(channels, channels, dropout, support_len=1)

    def forward(self, x, adj):
        x = self.diffusion_conv(x, [adj])
        x = x[-1, :, :, :]
        x = x.sum(2)
        x = x.permute(1, 0)
        x = self.fc0(x)
        x = torch.tanh(x)
        x = self.fc1(x)
        x = torch.tanh(x)
        x = self.fc2(x)
        x = torch.tanh(x)
        x = F.dropout(x, self.dropout, training=self.training)
        x = torch.log(F.softmax(x, dim=-1))
        x = gumbel_softmax(self.device, x, temperature=0.5, hard=True)
        mask = torch.eye(x.shape[0], x.shape[0]).bool().to(device=self.device)
        x.masked_fill_(mask, 0)
        return x


class Splitting(nn.Module):
    def __init__(self):
        super(Splitting, self).__init__()

    def even(self, x):
        return x[:, :, :, ::2]

    def odd(self, x):
        return x[:, :, :, 1::2]

    def forward(self, x):
        return (self.even(x), self.odd(x))



class IDGCN(nn.Module):
    def __init__(self, device, channels, splitting=True, num_nodes=170, dropout=0.25, pre_adj_len=1):
        super(IDGCN, self).__init__()

        device = device
        self.dropout = dropout
        self.pre_adj_len = pre_adj_len
        self.num_nodes = num_nodes
        self.splitting = splitting
        self.pre_graph = []
        self.split = Splitting()

        Conv1 = []
        Conv2 = []
        Conv3 = []
        Conv4 = []
        pad_l = 3
        pad_r = 3

        apt_size = 10
        aptinit = []
        self.pre_adj_len = 1
        self.supports = []
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10).to(device),
                                     requires_grad=True).to(device)
        self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes).to(device),
                                     requires_grad=True).to(device)

        Conv1 += [
            nn.ReplicationPad2d((pad_l, pad_r, 0, 0)),
            nn.Conv2d(channels, channels,
                      kernel_size=(1, 5), dilation=1, stride=1, groups=1),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(self.dropout),
            nn.Conv2d(channels, channels,
                      kernel_size=(1, 3), dilation=1, stride=1, groups=1),
            nn.Tanh(),
        ]
        Conv2 += [
            nn.ReplicationPad2d((pad_l, pad_r, 0, 0)),
            nn.Conv2d(channels, channels,
                      kernel_size=(1, 5), dilation=1, stride=1, groups=1),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(self.dropout),
            nn.Conv2d(channels, channels,
                      kernel_size=(1, 3), dilation=1, stride=1, groups=1),
            nn.Tanh()
        ]

        Conv4 += [
            nn.ReplicationPad2d((pad_l, pad_r, 0, 0)),
            nn.Conv2d(channels, channels,
                      kernel_size=(1, 5), dilation=1, stride=1, groups=1),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(self.dropout),
            nn.Conv2d(channels, channels,
                      kernel_size=(1, 3), dilation=1, stride=1, groups=1),
            nn.Tanh()
        ]
        Conv3 += [
            nn.ReplicationPad2d((pad_l, pad_r, 0, 0)),
            nn.Conv2d(channels, channels,
                      kernel_size=(1, 5), dilation=1, stride=1, groups=1),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(self.dropout),
            nn.Conv2d(channels, channels,
                      kernel_size=(1, 3), dilation=1, stride=1, groups=1),
            nn.Tanh()
        ]

        self.conv1 = nn.Sequential(*Conv1)
        self.conv2 = nn.Sequential(*Conv2)
        self.conv3 = nn.Sequential(*Conv3)
        self.conv4 = nn.Sequential(*Conv4)

        self.a = nn.Parameter(torch.rand(1).to(
            device=device), requires_grad=True).to(device)

        self.graph_generator = Graph_Generator(
            device, channels, num_nodes)

        self.diffusion_conv = Diffusion_GCN(
            channels, channels, dropout, support_len=self.pre_adj_len)

    @staticmethod
    def svd_init(apt_size, aptinit):
        m, p, n = torch.svd(aptinit)
        nodevec1 = torch.mm(m[:, :apt_size], torch.diag(p[:apt_size] ** 0.5))
        nodevec2 = torch.mm(torch.diag(
            p[:apt_size] ** 0.5), n[:, :apt_size].t())
        return nodevec1, nodevec2

    def forward(self, x):
        if self.splitting:
            (x_even, x_odd) = self.split(x)
        else:
            (x_even, x_odd) = x
        adaptive_adj = F.softmax(
            F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
        x1 = self.conv1(x_even)
        learn_adj = self.graph_generator(x1, adaptive_adj)
        dadj = learn_adj*self.a+adaptive_adj*(1-self.a)
        x1 = x1+self.diffusion_conv(x1, [dadj])
        d = x_odd.mul(torch.tanh(x1))
        x2 = self.conv2(x_odd)
        learn_adj = self.graph_generator(x2, adaptive_adj)
        dadj = learn_adj*self.a+adaptive_adj*(1-self.a)
        x2 = x2+self.diffusion_conv(x2, [dadj])
        c = x_even.mul(torch.tanh(x2))
        x3 = self.conv3(c)
        learn_adj = self.graph_generator(x3, adaptive_adj)
        dadj = learn_adj*self.a+adaptive_adj*(1-self.a)
        x3 = x3+self.diffusion_conv(x3, [dadj])
        x_odd_update = d - x3
        x4 = self.conv4(d)
        learn_adj = self.graph_generator(x4, adaptive_adj)
        dadj = learn_adj*self.a+adaptive_adj*(1-self.a)
        x4 = x4+self.diffusion_conv(x4, [dadj])
        x_even_update = c + x4
        return (x_even_update, x_odd_update, dadj)

class IDGCN_Tree(nn.Module):
    def __init__(self, device, num_nodes, channels, num_levels, dropout, pre_adj_len=1):
        super().__init__()
        self.levels = num_levels
        self.pre_graph = []

        self.IDGCN1 = IDGCN(splitting=True, channels=channels, device=device,
                            num_nodes=num_nodes, dropout=dropout, pre_adj_len=pre_adj_len)
        self.IDGCN2 = IDGCN(splitting=True, channels=channels, device=device,
                            num_nodes=num_nodes, dropout=dropout, pre_adj_len=pre_adj_len)
        self.IDGCN3 = IDGCN(splitting=True, channels=channels, device=device,
                            num_nodes=num_nodes, dropout=dropout, pre_adj_len=pre_adj_len)

        self.a = nn.Parameter(torch.rand(1).to(
            device=device), requires_grad=True).to(device)
        self.b = nn.Parameter(torch.rand(1).to(
            device=device), requires_grad=True).to(device)
        self.c = nn.Parameter(torch.rand(1).to(
            device=device), requires_grad=True).to(device)

    def concat(self, even, odd):
        even = even.permute(3, 1, 2, 0)
        odd = odd.permute(3, 1, 2, 0)
        len = even.shape[0]
        _ = []
        for i in range(len):
            _.append(even[i].unsqueeze(0))
            _.append(odd[i].unsqueeze(0))
        return torch.cat(_, 0).permute(3, 1, 2, 0)

    def forward(self, x, adj):
        x_even_update1, x_odd_update1, dadj1 = self.IDGCN1(x)
        concat0 = self.concat(x_even_update1, x_odd_update1)

        adj = dadj1
        return concat0, adj


class SHAMPIL(nn.Module):
    def __init__(
        self,
        num_nodes,
        input_dim=3,
        output_dim=1,
        out_steps=12,
        hidden_dim=64,
        num_layers=1,
        cheb_k=2,
        ycov_dim=2,
        tod_embedding_dim=8,
        dow_embedding_dim=8,
        node_embedding_dim=16,
        st_embedding_dim=16,
        tf_decay_steps=4000,
        use_teacher_forcing=True,
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.out_steps = out_steps
        self.num_layers = num_layers
        self.cheb_k = cheb_k
        self.ycov_dim = ycov_dim
        self.node_embedding_dim = node_embedding_dim
        self.st_embedding_dim = st_embedding_dim
        self.tf_decay_steps = tf_decay_steps
        self.use_teacher_forcing = use_teacher_forcing

        self.encoder_s = HimEncoder(
            num_nodes,
            input_dim,
            hidden_dim,
            cheb_k,
            num_layers,
            node_embedding_dim,
            meta_axis="S",
            # meta_axis=None,
        )
        self.encoder_t = HimEncoder(
            num_nodes,
            input_dim,
            hidden_dim,
            cheb_k,
            num_layers,
            tod_embedding_dim + dow_embedding_dim,
            meta_axis="T",
            # meta_axis=None,
        )

        self.decoder = HimDecoder(
            num_nodes,
            output_dim + ycov_dim,
            hidden_dim,
            cheb_k,
            num_layers,
            st_embedding_dim,
            # meta_axis=None,
        )

        self.out_proj = nn.Linear(hidden_dim, output_dim)

        self.tod_embedding = nn.Embedding(288, tod_embedding_dim)
        self.dow_embedding = nn.Embedding(7, dow_embedding_dim)
        self.node_embedding = nn.init.xavier_normal_(
            nn.Parameter(torch.empty(self.num_nodes, self.node_embedding_dim))
        )
        self.st_proj = nn.Linear(self.hidden_dim, self.st_embedding_dim)

        self.fc = fc(input_dim, 64)

        self.num_levels = 2
        apt_size = 10
        self.pre_graph = []
        pre_adj_len = 1
        residual_channels = 64
        dropout = 0.2
        device = 'cuda:0'
        self.pre_adj_len = len(self.pre_graph) + 1
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10).to(device),
                                     requires_grad=True).to(device)
        self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes).to(device),
                                     requires_grad=True).to(device)

        self.a = nn.Parameter(torch.rand(1).to(
            device=device), requires_grad=True).to(device)
        self.tree = IDGCN_Tree(
            device=device,
            channels=residual_channels,
            num_nodes=num_nodes,
            num_levels=self.num_levels,
            dropout=dropout,
            pre_adj_len=self.pre_adj_len,

        )
        self.diffusion_conv = Diffusion_GCN(
            residual_channels, residual_channels, dropout, support_len=self.pre_adj_len)
        self.mlp = nn.Conv2d(in_channels=64,
                                    out_channels=input_dim,
                                    kernel_size=(1, 1))



    def compute_sampling_threshold(self, batches_seen):
        return self.tf_decay_steps / (
            self.tf_decay_steps + np.exp(batches_seen / self.tf_decay_steps)
        )

    def forward(self, x, y_cov, labels=None, batches_seen=None):
        tod = x[:, -1, 0, 1]
        dow = x[:, -1, 0, 2]
        tod_emb = self.tod_embedding(
            (tod * 288).long()
        )
        
        dow_emb = self.dow_embedding(dow.long())
        time_embedding = torch.cat([tod_emb, dow_emb], dim=-1)

        support = torch.softmax(
            torch.relu(self.node_embedding @ self.node_embedding.T), dim=-1
        )
        x = self.fc(x)
        x = x.permute(0, 3, 2, 1)
        adaptive_adj = F.softmax(
            F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
        skip = x
        x, dadj = self.tree(x, adaptive_adj)
        x = skip + x
        adj = self.a * adaptive_adj + (1 - self.a) * dadj
        adj = self.pre_graph + [adj]
        gcn = self.diffusion_conv(x, adj)
        x = gcn + x
        x = self.mlp(x)
        x = x.permute(0, 3, 2, 1)
        h_s, _ = self.encoder_s(x, support, self.node_embedding)
        h_t, _ = self.encoder_t(x, support, time_embedding)

        h_last = (h_s + h_t)[:, -1, :, :]
        st_embedding = self.st_proj(h_last)
        support = torch.softmax(
            torch.relu(torch.einsum("bnc,bmc->bnm", st_embedding, st_embedding)),
            dim=-1,
        )

        ht_list = [h_last] * self.num_layers
        go = torch.zeros((x.shape[0], self.num_nodes, self.output_dim), device=x.device)
        out = []
        for t in range(self.out_steps):
            h_de, ht_list = self.decoder(
                torch.cat([go, y_cov[:, t, ...]], dim=-1),
                ht_list,
                support,
                st_embedding,
            )
            go = self.out_proj(h_de)
            out.append(go)
            if self.training and self.use_teacher_forcing:
                c = np.random.uniform(0, 1)
                if c < self.compute_sampling_threshold(batches_seen):
                    go = labels[:, t, ...]

        output = torch.stack(out, dim=1)
        return output
