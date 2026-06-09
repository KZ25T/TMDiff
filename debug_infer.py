import torch, numpy as np, h5py, sys
sys.path.insert(0, '.')
from GeneralModel.Hyper_unet_general import WavBEST
from GeneralModel.diffusion_general import GeneralDiffusion

dev = 'cuda'
sd = torch.load('/output/checkpoint/I150000_gen.pth', map_location=dev)
m = WavBEST(channels=[32, 64, 128, 256]).to(dev)
g = GeneralDiffusion(denoise_fn=m).to(dev)
g.load_state_dict(sd, strict=False)
g.eval()

d = h5py.File('/data/kz25t/TMDiff/valid_qb.h5')
gt = torch.from_numpy(d['gt'][0:1].astype(np.float32) / 2047.0).to(dev)
lms = torch.from_numpy(d['lms'][0:1].astype(np.float32) / 2047.0).to(dev)
pan = torch.from_numpy(d['pan'][0:1].astype(np.float32) / 2047.0).to(dev)
x_start = gt - lms

t = torch.tensor([50], device=dev)
x_recon = g.denoise_fn(torch.randn_like(x_start), t, pan, lms, 'QB')

print('pred range:', x_recon.min().item(), x_recon.max().item())
print('pred mean:', x_recon.mean().item())
print('GT range:', x_start.min().item(), x_start.max().item())
print('GT mean:', x_start.mean().item())
print('L1 (single-step):', (x_recon - x_start).abs().mean().item())

# 完整 100 步去噪测试 (p_sample_loop 内部已做 res2img，输出就是 HR)
g.set_new_noise_schedule({'schedule':'cosine','n_timestep':100}, device=torch.device(dev))
x_in = {'PAN': pan, 'MS': lms, 'Res': torch.zeros_like(lms)}
with torch.no_grad():
    out = g.super_resolution(x_in, continous=False, prompt='QB', guidance=1.0)
# out 可能是 (N,C,H,W) 或 (C,H,W)，取最后一张
if out.dim() == 4:
    hr_pred = out[-1:]
else:
    hr_pred = out.unsqueeze(0)
print('HR pred range:', hr_pred.min().item(), hr_pred.max().item())
print('HR pred mean:', hr_pred.mean().item())
print('HR GT range:', gt.min().item(), gt.max().item())
print('HR GT mean:', gt.mean().item())
print('HR pred shape:', hr_pred.shape)

# DPM-Solver 20步采样测试
print('\n--- DPM-Solver ---')
g.set_new_noise_schedule({'schedule':'cosine','n_timestep':100}, device=torch.device(dev))
with torch.no_grad():
    hr_dpm = g.sample_by_dpmsolver(x_in, prompt='QB')
print('DPM HR range:', hr_dpm.min().item(), hr_dpm.max().item())
print('DPM HR mean:', hr_dpm.mean().item())

# 算 SSIM/SAM
from skimage.metrics import structural_similarity
from numpy.linalg import norm as np_norm
sr_np = hr_dpm.squeeze(0).cpu().numpy().transpose(1,2,0)
gt_np = gt.squeeze(0).cpu().numpy().transpose(1,2,0)
ssim = structural_similarity(sr_np, gt_np, data_range=1, channel_axis=-1)
dot = np.sum(sr_np * gt_np, axis=2)
sam = np.mean(np.arccos(np.clip(dot / (np_norm(sr_np,axis=2) * np_norm(gt_np,axis=2) + 1e-10), -1, 1)))
print(f'SSIM: {ssim:.4f}, SAM: {np.degrees(sam):.2f} deg')
