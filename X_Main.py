"""
X_Main.py
Training/evaluation driver for the Recurrent ECC Transformer (X_Model.py).
Drop-in sibling of Main.py; the dataset, loop structure, metrics and logging
follow the original so results are directly comparable to ECCT baselines.

Typical runs (Polar(64,32)):
  Baseline-equivalent cost check (tied 2-layer block, 5 iterations ~ N=10
  effective depth at ~N=2 parameter count):
    python X_Main.py --code_type POLAR --code_n 64 --code_k 32 \
        --N_dec 2 --d_model 32 --T_iters 5

  With soft decision feedback and early exit reported at test time:
    python X_Main.py --code_type POLAR --code_n 64 --code_k 32 \
        --N_dec 2 --d_model 32 --T_iters 5 --feedback_mode soft --early_exit

  EEC substrate (EfficientMPT-style two-stream message passing, no V /
  global query / direct H projection; replaces the old YOCO branch C):
    python X_Main.py --code_type POLAR --code_n 64 --code_k 32 \
        --N_dec 1 --d_model 32 --T_iters 6 --block_type eec \
        --feedback_mode soft --early_exit [--iter_film]

Ablation notes:
  --T_iters 1 --feedback_mode none  ->  original ECCT with N_dec layers
                                        (merge params present but inert-ish).
  --block_type {ecct,eec}           ->  recurrent substrate (idea A vs E).
  --iter_film                       ->  per-iteration FiLM; ablates the
                                        rank-1-under-tying diversity risk.
  --feedback_mode {none,hard,soft}  ->  isolates decision feedback (idea D).
  --early_exit                      ->  inference-only; never changes BER of
                                        the T_iters-th iterate for samples
                                        that exit late, only skips work for
                                        samples whose syndrome is already 0.
"""
from __future__ import print_function
import argparse
import random
import os
from torch.utils.data import DataLoader
from torch.utils import data
from datetime import datetime
import logging
import time
import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

from X_Codes import (bin_to_sign, sign_to_bin, EbN0_to_std, BER, FER,
                     Get_Generator_and_Parity)
from X_Model import build_model

##################################################################


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


class ECC_Dataset(data.Dataset):
    """Identical to Main.py's dataset (zero-codeword training is valid for
    the recurrent model too: all inputs remain functions of |y| and H y_b)."""

    def __init__(self, code, sigma, len, zero_cw=True):
        self.code = code
        self.sigma = sigma
        self.len = len
        self.generator_matrix = code.generator_matrix.transpose(0, 1)
        self.pc_matrix = code.pc_matrix.transpose(0, 1)
        self.zero_word = torch.zeros((self.code.k)).long() if zero_cw else None
        self.zero_cw = torch.zeros((self.code.n)).long() if zero_cw else None

    def __len__(self):
        return self.len

    def __getitem__(self, index):
        if self.zero_cw is None:
            m = torch.randint(0, 2, (1, self.code.k)).squeeze()
            x = torch.matmul(m, self.generator_matrix) % 2
        else:
            m = self.zero_word
            x = self.zero_cw
        z = torch.randn(self.code.n) * random.choice(self.sigma)
        y = bin_to_sign(x) + z
        magnitude = torch.abs(y)
        syndrome = torch.matmul(sign_to_bin(torch.sign(y)).long(),
                                self.pc_matrix) % 2
        syndrome = bin_to_sign(syndrome)
        return (m.float(), x.float(), z.float(), y.float(),
                magnitude.float(), syndrome.float())


##################################################################

def train(model, device, train_loader, optimizer, epoch, LR, args):
    model.train()
    cum_loss = cum_ber = cum_fer = cum_samples = 0
    t = time.time()
    for batch_idx, (m, x, z, y, magnitude, syndrome) in enumerate(
            train_loader):
        y_d = y.to(device)
        z_mul = (y * bin_to_sign(x)).to(device)
        preds = model(magnitude.to(device), syndrome.to(device), y=y_d)
        loss, x_pred = model.loss(preds, z_mul, y_d,
                                  final_weight=args.final_weight)
        model.zero_grad()
        loss.backward()
        optimizer.step()
        ###
        ber = BER(x_pred, x.to(device))
        fer = FER(x_pred, x.to(device))
        cum_loss += loss.item() * x.shape[0]
        cum_ber += ber * x.shape[0]
        cum_fer += fer * x.shape[0]
        cum_samples += x.shape[0]
        if (batch_idx + 1) % 500 == 0 or batch_idx == len(train_loader) - 1:
            logging.info(
                f'Training epoch {epoch}, Batch {batch_idx + 1}/'
                f'{len(train_loader)}: LR={LR:.2e}, '
                f'Loss={cum_loss / cum_samples:.2e} '
                f'BER={cum_ber / cum_samples:.2e} '
                f'FER={cum_fer / cum_samples:.2e}')
    logging.info(f'Epoch {epoch} Train Time {time.time() - t}s\n')
    return cum_loss / cum_samples, cum_ber / cum_samples, cum_fer / cum_samples


##################################################################

def test(model, device, test_loader_list, EbNo_range_test, args, min_FER=100):
    model.eval()
    ber_list, fer_list, iters_list, cum_samples_all = [], [], [], []
    t = time.time()
    with torch.no_grad():
        for ii, test_loader in enumerate(test_loader_list):
            test_ber = test_fer = cum_count = cum_iters = 0.
            while True:
                (m, x, z, y, magnitude, syndrome) = next(iter(test_loader))
                y_d = y.to(device)
                if args.early_exit:
                    z_pred, iters = model.forward_early_exit(
                        magnitude.to(device), syndrome.to(device), y_d)
                    cum_iters += iters.float().sum().item()
                else:
                    preds = model(magnitude.to(device), syndrome.to(device),
                                  y=y_d)
                    z_pred = preds[-1]
                    cum_iters += args.T_iters * x.shape[0]
                x_pred = sign_to_bin(torch.sign(z_pred * torch.sign(y_d)))
                test_ber += BER(x_pred, x.to(device)) * x.shape[0]
                test_fer += FER(x_pred, x.to(device)) * x.shape[0]
                cum_count += x.shape[0]
                if (min_FER > 0 and test_fer > min_FER and cum_count > 1e5) \
                        or cum_count >= 1e9:
                    break
            cum_samples_all.append(cum_count)
            ber_list.append(test_ber / cum_count)
            fer_list.append(test_fer / cum_count)
            iters_list.append(cum_iters / cum_count)
            print(f'Test EbN0={EbNo_range_test[ii]}, '
                  f'BER={ber_list[-1]:.2e}, avg_iters={iters_list[-1]:.2f}')
        logging.info('Test FER ' + ' '.join(
            [f'{ebno}: {elem:.2e}' for elem, ebno
             in zip(fer_list, EbNo_range_test)]))
        logging.info('Test BER ' + ' '.join(
            [f'{ebno}: {elem:.2e}' for elem, ebno
             in zip(ber_list, EbNo_range_test)]))
        logging.info('Test -ln(BER) ' + ' '.join(
            [f'{ebno}: {-np.log(elem):.2e}' for elem, ebno
             in zip(ber_list, EbNo_range_test)]))
        logging.info('Test avg iterations ' + ' '.join(
            [f'{ebno}: {elem:.2f}' for elem, ebno
             in zip(iters_list, EbNo_range_test)]))
    logging.info(f'# of testing samples: {cum_samples_all}\n'
                 f' Test Time {time.time() - t} s\n')
    return ber_list, fer_list, iters_list


##################################################################

def main(args):
    code = args.code
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args, dropout=0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    logging.info(model)
    logging.info(f'# of Parameters: '
                 f'{np.sum([np.prod(p.shape) for p in model.parameters()])}')
    EbNo_range_test = range(4, 7)
    EbNo_range_train = range(2, 8)
    std_train = [EbN0_to_std(ii, code.k / code.n) for ii in EbNo_range_train]
    std_test = [EbN0_to_std(ii, code.k / code.n) for ii in EbNo_range_test]
    train_dataloader = DataLoader(
        ECC_Dataset(code, std_train,
                    len=args.batch_size * args.batches_per_epoch,
                    zero_cw=True),
        batch_size=int(args.batch_size), shuffle=True,
        num_workers=args.workers)
    test_dataloader_list = [
        DataLoader(ECC_Dataset(code, [std_test[ii]],
                               len=int(args.test_batch_size), zero_cw=False),
                   batch_size=int(args.test_batch_size), shuffle=False,
                   num_workers=args.workers)
        for ii in range(len(std_test))]
    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        loss, ber, fer = train(model, device, train_dataloader, optimizer,
                               epoch, LR=scheduler.get_last_lr()[0], args=args)
        scheduler.step()
        if loss < best_loss:
            best_loss = loss
            torch.save(model, os.path.join(args.path, 'best_model'))
        if epoch % 300 == 0 or epoch in [1, args.epochs]:
            test(model, device, test_dataloader_list, EbNo_range_test, args)


##################################################################

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch Recurrent ECCT')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--gpus', type=str, default='-1', help='gpus ids')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--test_batch_size', type=int, default=2048)
    parser.add_argument('--batches_per_epoch', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)

    # Code args
    parser.add_argument('--code_type', type=str, default='POLAR',
                        choices=['BCH', 'POLAR', 'LDPC', 'CCSDS', 'MACKAY'])
    parser.add_argument('--code_k', type=int, default=32)
    parser.add_argument('--code_n', type=int, default=64)
    parser.add_argument('--standardize', action='store_true')

    # Model args (ECCT)
    parser.add_argument('--N_dec', type=int, default=2,
                        help='layers in the SHARED (weight-tied) block')
    parser.add_argument('--d_model', type=int, default=32)
    parser.add_argument('--h', type=int, default=8)

    # Model args (RLT-style recurrence)
    parser.add_argument('--block_type', type=str, default='ecct',
                        choices=['ecct', 'eec'],
                        help='recurrent substrate: ecct = masked '
                             'self-attention (Choukroun&Wolf); eec = '
                             'EfficientMPT two-stream message passing '
                             '(no V, global query, direct H projection)')
    parser.add_argument('--T_iters', type=int, default=5,
                        help='number of iterations of the tied block; '
                             'effective depth = T_iters * N_dec '
                             '(for eec: N_dec = M/S pair-blocks per '
                             'iteration; one pair = one MP iteration)')
    parser.add_argument('--iter_film', action='store_true',
                        help='per-iteration scale/shift (O(T*d) params) to '
                             'restore depth diversity under weight tying; '
                             'most relevant for the rank-1 eec substrate')
    parser.add_argument('--alpha_feedback', type=float, default=0.1,
                        help='RLT merge feedback scale alpha')
    parser.add_argument('--feedback_mode', type=str, default='none',
                        choices=['none', 'hard', 'soft'],
                        help='decision-feedback syndrome update between '
                             'iterations (idea D)')
    parser.add_argument('--final_weight', type=float, default=2.0,
                        help='deep-supervision weight of the last iteration')
    parser.add_argument('--merge_mode', type=str, default='gated',
                        choices=['gated', 'ungated', 'none'],
                        help='evidence re-injection: gated (proposed), '
                             'ungated (no gate), none (plain weight tying: '
                             'evidence enters only at t=1)')
    parser.add_argument('--no_deep_sup', action='store_true',
                        help='train on the final iterate only (ablation)')
    parser.add_argument('--early_exit', action='store_true',
                        help='at test time, stop per sample once the hard '
                             'decision satisfies H x = 0 (idea B)')

    args = parser.parse_args()
    args.deep_sup = not args.no_deep_sup
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    set_seed(args.seed)

    class Code():
        pass
    code = Code()
    code.k = args.code_k
    code.n = args.code_n
    code.code_type = args.code_type
    G, H = Get_Generator_and_Parity(code, standard_form=args.standardize)
    code.generator_matrix = torch.from_numpy(G).transpose(0, 1).long()
    code.pc_matrix = torch.from_numpy(H).long()
    args.code = code

    model_dir = os.path.join(
        'Results_RECCT',
        args.code_type + '__Code_n_' + str(args.code_n) + '_k_'
        + str(args.code_k) + '__' + args.block_type + '_N' + str(args.N_dec)
        + '_T' + str(args.T_iters) + '_fb_' + args.feedback_mode
        + ('_film' if args.iter_film else '')
        + ('' if args.merge_mode == 'gated' else '_mm' + args.merge_mode)
        + ('' if args.deep_sup else '_nods') + '__'
        + datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
        + '_s' + str(args.seed)
        + '_' + os.environ.get('SLURM_JOB_ID', '0'))
    os.makedirs(model_dir, exist_ok=True)
    args.path = model_dir
    handlers = [logging.FileHandler(os.path.join(model_dir, 'logging.txt'))]
    handlers += [logging.StreamHandler()]
    logging.basicConfig(level=logging.INFO, format='%(message)s',
                        handlers=handlers)
    logging.info(f"Path to model/logs: {model_dir}")
    logging.info(args)

    main(args)
