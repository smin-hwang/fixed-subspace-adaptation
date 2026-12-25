from pathlib import Path
import os,sys
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
assert not torch.cuda.is_available()
torch.set_num_threads(2)
