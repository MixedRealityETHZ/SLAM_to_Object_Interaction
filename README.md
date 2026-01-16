# About This Fork
This repository is a fork of the original [MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM). The fork adds support for using a Meta Quest 3 as the input device for SLAM and streaming live feedback by overlaying the generated point cloud on the Quest passthrough view.

# Getting Started
## Installation (tested flow)
The commands below reflect a working setup used for this fork (CUDA 12.4 toolchain, PyTorch 2.5.1).
```
conda create -n mast3r python=3.11
conda activate mast3r

pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
conda install -c pytorch -c nvidia pytorch-cuda=12.4 cuda-toolkit=12.4 cuda-cccl_linux-64=12.4

pip install -e ./thirdparty/mast3r/ --no-build-isolation
python -m pip uninstall -y opencv-python opencv-python-headless
python -m pip install "numpy==1.26.4" "opencv-python<4.12"
python -m pip install -e thirdparty/in3d
pip install --no-build-isolation -e .
pip install -r ./requirements.txt
```

If you cloned without `--recursive`, initialize submodules first:
```
git submodule update --init --recursive
```
Setup the checkpoints for MASt3R and retrieval.  The license for the checkpoints and more information on the datasets used is written [here](https://github.com/naver/mast3r/blob/mast3r_sfm/CHECKPOINTS_NOTICE).
```
mkdir -p checkpoints/
wget https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth -P checkpoints/
wget https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth -P checkpoints/
wget https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_codebook.pkl -P checkpoints/
```
The second part of the project lets the user set points on objects he wants to segment. for the segmentation we use a fork of sam2 which just enables png to be loaded as well. to install that run:
```
#make sure the conda environment is activated
cd sam2
pip install -e .
cd checkpoints
./download_ckpts.sh
cd ../..
```

For communication between the Quest and the server we use ROS2. This is not possible to do in a conda environment as far as we are aware. Install ROS2 so you can run `source /opt/ros/kilted/setup.bash` without an error, then set up the ROS2 virtual env:
```
cd utils
python3 -m venv .venv
pip install -r requirements.txt
```

Before running the full workflow, update the `MAST3R_PYTHON` path in `utils/segmentor/jsonl2points.py` to point at the Python interpreter inside your MASt3R-SLAM conda environment. To find it:
```
conda activate <your_env_name>
which python
```


## Quest 3 Setup (USB + ROS2 + SLAM)
This fork supports running MASt3R-SLAM with a Meta Quest 3 as the input device and live pointcloud overlay.

1) Connect Quest to the server via USB-C and enable ADB.
```
adb tcpip 5555
```

2) Unplug USB-C and connect over Wi-Fi:
```
adb connect <quest_ip>:5555
adb devices
```

3) Create a virtual camera (for Quest passthrough as a webcam):
```
sudo modprobe v4l2loopback
```

4) In the ROS2 virtual environment, start the ROS TCP endpoint:
```
ros2 run ros_tcp_endpoint default_server_endpoint
```

5) In the same ROS2 environment, start the Quest connector/bridge:
```
python3 utils/quest_connector/ros_topic_bridge.py --config utils/quest_connector/bridge_config.yaml
```

6) Attach Quest camera to the virtual camera device:
```
scrcpy --video-source=camera --camera-id=50 --max-fps 15 --camera-size=1280x960 --v4l2-sink=/dev/video0 --no-video-playback
```

7) Before starting SLAM, launch the Quest app that streams poses and receives points.
To restart the Quest app:
```
adb shell am force-stop com.RSL.teleoperation
adb shell monkey -p com.RSL.teleoperation 1
```

8) Run MASt3R-SLAM in the conda environment created for this repo:
```
python main.py --dataset quest
```
Instead of running all the scripts by itself you can also run the utils/setup_everything.py script as well and then run slam

