"""CPU-only dependency and compiler checks; no model downloads, hidden data or GPU devices.

Run as uid 1000 with --network none. The LIBERO check runs in a child process with a new empty HOME and no terminal.
"""
import importlib.metadata as md
import json,os,subprocess,sys,tempfile
from pathlib import Path
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
Path(os.environ.get('TMPDIR','/tmp')).mkdir(parents=True,exist_ok=True)
LIBERO_CHECK = r'''
import os
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
suite = benchmark.get_benchmark_dict()["libero_spatial"]()          # as libero_eval.task_info / make_env
task = suite.get_task(0)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
inits = np.asarray(suite.get_task_init_states(0))                    # LIBERO's published initial states
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
env.seed(0)
env.reset()
obs = env.set_init_state(inits[0])
for action in [[0, 0, 0, 0, 0, 0, -1.0]] * 10 + [[0.2, 0, 0, 0, 0, 0, -1.0]] * 5:
    obs, reward, done, info = env.step(np.array(action))
image = np.asarray(obs["agentview_image"])
assert image.shape == (128, 128, 3) and image.dtype == np.uint8 and image.std() > 1.0, (image.shape, image.std())
assert np.asarray(obs["robot0_eye_in_hand_image"]).shape == (128, 128, 3)
env.close()
print(json.dumps({"task": task.language, "init_states": list(inits.shape), "image_mean": float(image.mean())}))
'''
import numpy as np,scipy,sklearn,torch,triton,transformers,torchaudio,torchvision,diffusers,flash_attn
import einops,pytorch_fid,gymnasium as gym,gym_pusht,pymunk
import gsplat,h5py,mujoco,robosuite,libero.libero,num2words
from transformers import BertConfig,BertModel
from diffusers import UNet2DModel
from sklearn.ensemble import HistGradientBoostingRegressor
subprocess.run(['python3','-m','pip','check'],check=True)
assert torch.cuda.device_count()==0, 'validation must have no GPU devices'
expected={'MUJOCO_GL':'egl','PYOPENGL_PLATFORM':'egl','NVIDIA_DRIVER_CAPABILITIES':'compute,utility,graphics',
          'LIBERO_CONFIG_PATH':'/etc/libero',
          'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
assert {k:os.environ.get(k) for k in expected}==expected, {k:os.environ.get(k) for k in expected}
torch.set_num_threads(2)
rng=np.random.default_rng(0);x=rng.normal(size=(64,4));y=x.sum(1)
pred=HistGradientBoostingRegressor(max_iter=2).fit(x,y).predict(x)
assert np.isfinite(pred).all()
model=BertModel(BertConfig(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2))
assert model(torch.ones((1,4),dtype=torch.long)).last_hidden_state.shape==(1,4,16)
model=UNet2DModel(sample_size=8,in_channels=3,out_channels=3,layers_per_block=1,block_out_channels=(16,32),
                  down_block_types=('DownBlock2D','DownBlock2D'),up_block_types=('UpBlock2D','UpBlock2D'),norm_num_groups=8)
assert model(torch.randn(1,3,8,8),1).sample.shape==(1,3,8,8)
assert torchaudio.functional.resample(torch.randn(1,160),16000,8000).shape==(1,80)
assert torchvision.ops.nms(torch.tensor([[0.,0.,1.,1.]]),torch.tensor([1.]),0.5).tolist()==[0]
env=gym.make('gym_pusht/PushT-v0');obs,_=env.reset(seed=0)
step=env.step(env.action_space.sample());env.close()
assert np.isfinite(obs).all() and np.isfinite(step[1])
with tempfile.TemporaryDirectory() as directory:
    source=Path(directory)/'smoke.cu';obj=Path(directory)/'smoke.o'
    source.write_text('extern "C" __global__ void smoke(float *x) { x[threadIdx.x] += 1.0f; }\n')
    subprocess.run(['nvcc','-c','-arch=sm_70',str(source),'-o',str(obj)],check=True,capture_output=True,text=True)
    assert obj.stat().st_size>0
    with h5py.File(Path(directory)/'smoke.hdf5','w') as handle:
        handle['data/demo_0/actions']=np.arange(14,dtype=np.float64).reshape(2,7)
    with h5py.File(Path(directory)/'smoke.hdf5','r') as handle:
        assert handle['data/demo_0/actions'][1,6]==13.0
# gsplat's CUDA extension is built into the image (no just-in-time compile): import it directly, list its SASS.
import gsplat.csrc
csrc=Path(gsplat.csrc.__file__)
assert csrc.parent==Path(gsplat.__file__).parent, csrc
from gsplat.cuda._backend import _C
assert _C is gsplat.csrc
def cuda_archs(kind):
    listing=subprocess.run(['cuobjdump','--list-'+kind,str(csrc)],check=kind=='elf',capture_output=True,text=True).stdout
    return sorted({part for word in listing.split() for part in word.split('.') if part.startswith('sm_')})
gsplat_archs={'sass':cuda_archs('elf'),'ptx':cuda_archs('ptx')}
assert {'sm_80','sm_86','sm_89'}<=set(gsplat_archs['sass']), gsplat_archs
config=Path(os.environ['LIBERO_CONFIG_PATH'])/'config.yaml'
assert config.is_file() and Path(libero.libero.__file__).parent==Path('/opt/libero/libero/libero')
benchmark_py=Path(libero.libero.__file__).parent/'benchmark'/'__init__.py'
assert 'safe_globals(' in benchmark_py.read_text() and 'weights_only' not in benchmark_py.read_text(), benchmark_py
# No GPU here, so no EGL device: this check renders with osmesa (sessions and judges use EGL on their GPU).
with tempfile.TemporaryDirectory() as home:
    child=subprocess.run([sys.executable,'-c','import json\n'+LIBERO_CHECK],
                         env={**os.environ,'HOME':home,'MUJOCO_GL':'osmesa','PYOPENGL_PLATFORM':'osmesa'},
                         stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=900)
    assert child.returncode==0, child.stdout[-2000:]+child.stderr[-4000:]
    libero_result=json.loads(child.stdout.strip().splitlines()[-1])
    assert not Path(home,'.libero').exists(), 'LIBERO wrote a config into HOME'
names=['numpy','scipy','scikit-learn','torch','triton','transformers','tokenizers','torchaudio','torchvision',
       'huggingface-hub','flash-attn','einops','diffusers','pytorch-fid','gymnasium','gym-pusht','pymunk','ninja',
       'gsplat','libero','robosuite','mujoco','bddl','h5py','gym','matplotlib','easydict','num2words']
print(json.dumps({'passed':True,'gpu_devices':0,'checks':['pip_check','scientific_python','hf_cpu_forward',
    'diffusion_cpu_forward','audio_cpu','vision_cpu','pusht_reset_and_step','nvcc_sm70_compile','flash_attn_import',
    'image_environment','h5py_roundtrip','gsplat_prebuilt_extension','libero_offscreen_reset_and_step'],
    'gsplat_archs':gsplat_archs,'libero':libero_result,
    'versions':{name:md.version(name) for name in names}},sort_keys=True))
