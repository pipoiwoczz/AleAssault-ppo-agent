# config file
ROM_PATH = "assault.bin"

# Stored model
LOAD_PATH = "pretrained model/assault_128.1.pt"

# Training hyperparameters
NUM_ENVS = 8  # number of process
TOTAL_STEPs = 2_000_000
N_STEPS = 128
MINIBATCH_SIZE = 128
EPOCHS = 4
SAVE_PATH = "assault.pt"

GAMMA = 0.99
LAM = 0.95
ENT_COEF = 0.01
VF_COEF = 0.5
LR = 3e-4
CLIP_EPS = 0.2
MAX_GRAD_NORM = 0.5

LOG_INTERVAL = 10
CHECKPOINT_STEPS = 10_000

