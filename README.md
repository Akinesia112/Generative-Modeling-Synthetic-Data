[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/UPVOpvc0)
# ML Assignment 4: Generative Models

This repository contains the implementation for Assignment 4 of the Machine Learning (CSIE5043) course, Fall 2025, at National Taiwan University. In this assignment, we study generative modeling on 2D synthetic datasets by implementing and comparing three representative model families: GAN, DDPM, and DDIM. The primary objective is to train these models on the checkerboard dataset and evaluate their ability to learn and reproduce the target distribution. Implementing MeanFlow is optional and will be counted as extra credit.


## 🧩 Setup
To install all required dependencies, simply run:
```
uv sync
```
> [!TIP]
> Ensure that uv is installed beforehand: `pip install uv`
If you need additional packages, please obtain approval from the TA in advance.


## 🏋️ Training
To start training:
```
uv run train.py
```


## 📦 Generating Submission
To generate predictions for submission:
```
bash script/run_problem_{1, 2a, 2b, adv}.sh
```


## 🧪 Experiment Results

### Main Results
<table>
  <tr>
    <td>Methods</td>
    <td>#Step</td>
    <td>ED</td>
    <td>WD</td>
  </tr>
  <tr>
    <td>GAN</td>
    <td>1</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
  <tr>
    <td>DDPM</td>
    <td>1000</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>1000</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>500</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>100</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>10</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>1</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
  <tr>
    <td>(MeanFlow)</td>
    <td>1</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
</table>

> Observation / Insight: TBD


### Ablation Study

#### DDPM
#Step: 1000
<table>
  <tr>
    <td>Time Embedding</td>
    <td>ED</td>
    <td>WD</td>
  </tr>
  <tr>
    <td>Learned Embedding</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
  <tr>
    <td>Sinusoidal Positional Embedding</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
</table>

> Observation / Insight: TBD

#### DDIM
#Step: TBD
<table>
  <tr>
    <td>eta</td>
    <td>ED</td>
    <td>WD</td>
  </tr>
  <tr>
    <td>0</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
  <tr>
    <td>TBD</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
  <tr>
    <td>TBD</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
  <tr>
    <td>TBD</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
  <tr>
    <td>1</td>
    <td>TBD</td>
    <td>TBD</td>
  </tr>
</table>

> Observation / Insight: TBD


### Learning Curve Analysis

In this section, you need to plot line charts for key metrics over time.

#### Training steps vs Training Loss: TBD
- GAN: TBD
- DDPM: TBD

> Observation / Insight: TBD

#### Per 100 epochs vs Energy Distance: TBD
- GAN: TBD
- DDPM: TBD

> Observation / Insight: TBD

#### Per 100 epochs vs 2-Wasserstein Distance: TBD
- GAN: TBD
- DDPM: TBD

> Observation / Insight: TBD


### Visualization

In this section, you will visualize the learned distributions through GIF animations and figures.

### GIF of training progression (learned distribution over epochs)
- GAN: TBD
- DDPM: TBD

> Observation / Insight: TBD

### Figure of final learned distribution
- GAN: TBD
- DDPM: TBD
- DDIM: TBD

> Observation / Insight: TBD


📚 Notes
- Ensure your results are reproducible by fixing random seeds and clearly specifying configurations.
- All figures, tables, and experiment descriptions should be self-contained and interpretable without referring to external materials.
- Please maintain clarity and organization throughout your report and code structure.
