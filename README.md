# Autonomous AI Agent: Flappy Bird using Deep Q-Network (DQN)

##  Overview
This repository contains the implementation of a Reinforcement Learning agent capable of autonomously mastering the game "Flappy Bird". The project was built from scratch using **PyTorch** and **Gymnasium**, utilizing a **Deep Q-Network (DQN)** to learn optimal obstacle-avoidance strategies through trial and error.

##  Reinforcement Learning Architecture
* **Deep Q-Network (DQN):** A Multi-Layer Perceptron (MLP) acts as the function approximator to estimate the Q-values (expected future rewards) for the agent's actions (jump vs. do nothing).
* **Experience Replay Buffer:** A memory buffer of 100,000 transitions prevents the network from "forgetting" past experiences and breaks the correlation between consecutive frames during training.
* **Target Network & Soft Updates:** A decoupled target network, updated gradually via a Polyak averaging factor ($	au = 0.005$), stabilizes the training process and prevents catastrophic divergence of the loss function.
* **Exploration Strategy:** Implemented a linear Epsilon-Greedy decay over 80,000 episodes to balance exploring new actions and exploiting known winning strategies.

##  Tech Stack & Hyperparameters
* **Libraries:** PyTorch, Gymnasium (`flappy-bird-gymnasium`), NumPy, Matplotlib
* **Optimizer:** AdamW ($lr = 10^{-4}$)
* **Loss Function:** SmoothL1Loss (Huber Loss) to handle outlier gradients effectively.
* **Discount Factor ($\gamma$):** 0.99

##  Repository Structure
* `flappy_bird.ipynb`: The primary training pipeline, including environment setup, network architecture, the 100k-episode training loop, and video rendering code.
* `flappy_bird_test.ipynb`: An inference script used to load the pre-trained `.pth` weights and run the agent in real-time `render_mode="human"`.
* `models/`: Contains the finalized, optimized PyTorch weights (`.pth`).
* `videos_locales/`: Video demonstrations of the trained agent successfully navigating the environment.

##  Author
**Mohammed Essalhi**
* [LinkedIn](https://linkedin.com/in/mohammed-essalhi-23794b24b)
