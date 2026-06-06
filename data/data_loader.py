"""
MGRec 数据加载器
基于 MMHCL load_data.py 重构，适配 MGRec 数据格式
"""

import numpy as np
import random as rd
import scipy.sparse as sp
from time import time
import json
import os

import torch

from utils.parser import parse_args

args = parse_args()


class Data(object):
    """
    数据加载与预处理

    支持数据集: MicroLens, Amazon (Clothing/Sports)
    自动处理: 用户ID映射、邻接矩阵构建、多模态特征加载
    """
    def __init__(self, path, batch_size):
        if path.endswith('MicroLens') or 'MicroLens' in os.path.basename(path):
            self.path = path + '/5-core-10000items'
        else:
            self.path = path + '/%d-core' % args.core
        self.batch_size = batch_size

        train_file = self.path + '/train.json'
        val_file = self.path + '/val.json'
        test_file = self.path + '/test.json'

        self.n_users, self.n_items = 0, 0
        self.n_train, self.n_test, self.n_val = 0, 0, 0
        self.neg_pools = {}
        self.exist_users = []

        train = json.load(open(train_file))
        test = json.load(open(test_file))
        val = json.load(open(val_file))

        for uid, items in train.items():
            if len(items) == 0:
                continue
            uid = int(uid)
            self.exist_users.append(uid)
            self.n_items = max(self.n_items, max(items))
            self.n_train += len(items)

        for uid, items in test.items():
            uid = int(uid)
            try:
                self.n_items = max(self.n_items, max(items))
                self.n_test += len(items)
            except:
                continue

        for uid, items in val.items():
            uid = int(uid)
            try:
                self.n_items = max(self.n_items, max(items))
                self.n_val += len(items)
            except:
                continue

        if "Amazon2023" in self.path:
            self.n_items = 50000

        self.n_users = len(self.exist_users)
        self.user_id_map = {uid: idx for idx, uid in enumerate(self.exist_users)}
        self.print_statistics()

        self.R = sp.dok_matrix((self.n_users, self.n_items), dtype=np.float32)
        self.R_Item_Interacts = sp.dok_matrix((self.n_items, self.n_items), dtype=np.float32)
        self.train_items, self.test_set, self.val_set = {}, {}, {}

        for uid, train_items in train.items():
            if len(train_items) == 0:
                continue
            uid = int(uid)
            if uid not in self.user_id_map:
                continue
            user_idx = self.user_id_map[uid]
            max_item_id = self.n_items
            train_items_0base = [i - 1 for i in train_items if 1 <= i <= max_item_id]
            for idx, i in enumerate(train_items_0base):
                self.R[user_idx, i] = 1.
            if len(train_items_0base) > 0:
                self.train_items[user_idx] = train_items_0base

        self.R = self.R[:self.n_users, :]

        for uid, test_items in test.items():
            uid = int(uid)
            if uid not in self.user_id_map:
                continue
            user_idx = self.user_id_map[uid]
            if len(test_items) == 0:
                continue
            try:
                max_item_id = self.n_items
                test_items_0base = [i - 1 for i in test_items if 1 <= i <= max_item_id]
                if len(test_items_0base) > 0:
                    self.test_set[user_idx] = test_items_0base
            except:
                continue

        for uid, val_items in val.items():
            uid = int(uid)
            if uid not in self.user_id_map:
                continue
            user_idx = self.user_id_map[uid]
            if len(val_items) == 0:
                continue
            try:
                max_item_id = self.n_items
                val_items_0base = [i - 1 for i in val_items if 1 <= i <= max_item_id]
                if len(val_items_0base) > 0:
                    self.val_set[user_idx] = val_items_0base
            except:
                continue

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse.FloatTensor(indices, values, shape)

    def print_statistics(self):
        print('n_users=%d, n_items=%d' % (self.n_users, self.n_items))
        print('n_interactions=%d' % (self.n_train + self.n_test))
        print('n_train=%d, n_test=%d, sparsity=%.5f' % (
            self.n_train, self.n_test, (self.n_train + self.n_test) / (self.n_users * self.n_items)))

    def sample(self):
        available_users = list(self.train_items.keys())
        if not available_users:
            raise ValueError("No available training users!")
        batch_size = min(self.batch_size, len(available_users))
        users_idx = rd.sample(available_users, batch_size)

        def sample_pos_items_for_u(u_idx, num):
            pos_items = self.train_items[u_idx]
            n_pos_items = len(pos_items)
            if n_pos_items <= 0:
                return [0] * num
            pos_batch = []
            while True:
                if len(pos_batch) == num:
                    break
                pos_id = np.random.randint(low=0, high=n_pos_items, size=1)[0]
                pos_i_id = pos_items[pos_id]
                if pos_i_id not in pos_batch:
                    pos_batch.append(pos_i_id)
            return pos_batch

        def sample_neg_items_for_u(u_idx, num):
            neg_items = []
            while True:
                if len(neg_items) == num:
                    break
                neg_id = np.random.randint(low=0, high=self.n_items, size=1)[0]
                if neg_id not in self.train_items[u_idx] and neg_id not in neg_items:
                    neg_items.append(neg_id)
            return neg_items

        pos_items, neg_items = [], []
        for u_idx in users_idx:
            pos_items += sample_pos_items_for_u(u_idx, 1)
            neg_items += sample_neg_items_for_u(u_idx, 1)
        return users_idx, pos_items, neg_items

    def get_UI_mat(self, norm_type='sym'):
        print("Loading UI_mat:(" + norm_type + ")")
        t = time()
        try:
            UI_mat = torch.load(self.path + '/UI_mat_' + norm_type + ".pth")
            if UI_mat.shape[0] != self.n_users + self.n_items:
                raise Exception("Dimension mismatch")
        except Exception:
            adj_mat = sp.dok_matrix((self.n_users + self.n_items, self.n_users + self.n_items), dtype=np.float32)
            R = self.R.todok()
            for (u, i), value in R.items():
                adj_mat[u, self.n_users + i] = value
                adj_mat[self.n_users + i, u] = value

            def normalized_adj_sparse(adj):
                adj = adj.tocoo().astype(np.float32)
                rowsum = np.array(adj.sum(axis=1)).flatten()
                d_inv_sqrt = np.power(rowsum, -0.5)
                d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
                d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
                norm_adj = d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt)
                return norm_adj

            norm_adj_mat = normalized_adj_sparse(adj_mat)
            norm_adj_mat_coo = norm_adj_mat.tocoo()
            indices = torch.from_numpy(np.vstack((norm_adj_mat_coo.row, norm_adj_mat_coo.col)).astype(np.int64))
            values = torch.from_numpy(norm_adj_mat_coo.data)
            shape = torch.Size(norm_adj_mat_coo.shape)
            UI_mat = torch.sparse.FloatTensor(indices, values, shape)
            torch.save(UI_mat, self.path + '/UI_mat_' + norm_type + ".pth")
        print("End Load UI_mat:[%.1fs](" % (time() - t) + norm_type + ")")
        return UI_mat

    def get_U2U_mat(self, norm_type='rw'):
        print("Loading User_mat:(" + norm_type + ")")
        t = time()
        try:
            User_mat = torch.load(self.path + '/User_mat_' + norm_type + ".pth")
            if User_mat.shape[0] != self.n_users:
                raise Exception("Dimension mismatch")
        except Exception:
            import scipy.sparse as sp
            U2U_sp = self.R @ self.R.T
            U2U_sp.setdiag(0)
            U2U_sp.eliminate_zeros()
            if norm_type == 'rw':
                row_sum = U2U_sp.sum(axis=1).A1
                row_sum[row_sum == 0] = 1
                D_inv = sp.diags(1 / row_sum)
                U2U_sp_normalized = D_inv @ U2U_sp
            elif norm_type == 'sym':
                row_sum = U2U_sp.sum(axis=1).A1
                row_sum[row_sum == 0] = 1
                D_inv_sqrt = sp.diags(1 / np.sqrt(row_sum))
                U2U_sp_normalized = D_inv_sqrt @ U2U_sp @ D_inv_sqrt
            else:
                U2U_sp_normalized = U2U_sp
            User_mat = self.sparse_mx_to_torch_sparse_tensor(U2U_sp_normalized)
            torch.save(User_mat, self.path + '/User_mat_' + norm_type + ".pth")
        print("End Load User_mat:[%.1fs](" % (time() - t) + norm_type + ")")
        return User_mat

    def get_multimodal_feats(self):
        """直接获取原始三模态特征"""
        print("Loading multimodal features...")
        t = time()
        image_feats = np.load('{}{}/image_feat.npy'.format(args.data_path, args.dataset))
        text_feats = np.load('{}{}/text_feat.npy'.format(args.data_path, args.dataset))
        audio_feats = np.load('{}{}/audio_feat.npy'.format(args.data_path, args.dataset))

        image_feats = torch.from_numpy(image_feats).float()
        text_feats = torch.from_numpy(text_feats).float()
        audio_feats = torch.from_numpy(audio_feats).float()

        image_feats = image_feats[:self.n_items, :]
        text_feats = text_feats[:self.n_items, :]
        audio_feats = audio_feats[:self.n_items, :]

        print("Features loaded [aligned: %d] [time: %.1fs]" % (self.n_items, time() - t))
        return image_feats, text_feats, audio_feats
