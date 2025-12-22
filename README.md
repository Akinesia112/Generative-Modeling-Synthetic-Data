[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/UPVOpvc0)
# ML Assignment 4: Generative Models

This repository contains the implementation for Assignment 4 of the Machine Learning (CSIE5043) course, Fall 2025, at National Taiwan University. In this assignment, we study generative modeling on 2D synthetic datasets by implementing and comparing three representative model families: GAN, DDPM, and DDIM. The primary objective is to train these models on the checkerboard dataset and evaluate their ability to learn and reproduce the target distribution. Implementing MeanFlow is optional and will be counted as extra credit.


## 🧩 Setup
To install all required dependencies, simply run:
```
conda create -n mla4 python=3.10
conda activate mla4
uv venv --python python3.10
uv sync
uv run python --version
uv add wandb
```
> [!TIP]
> Ensure that uv is installed beforehand: `pip install uv`
If you need additional packages, please obtain approval from the TA in advance.


## 🏋️ Training
To start training:
```
uv run train.py -m gan
uv run train.py -m ddpm
uv run train.py -m meanflow
```

sanity check
```
uv run generate_sample.py -m ddpm
ls results/ddpm.png results/ddpm_generated_sample.npy
```

## 📦 Generating Submission
To generate predictions for submission:
```
bash scripts/run_problem_{1, 2a, 2b, adv}.sh

# sweep ddim steps
uv run generate_sample.py -m ddim --eta 1.0 --sweep_steps 1000,500,100, 10,1
# sweep ddpm steps
uv run generate_sample.py -m ddpm --eta 1.0 --sweep_steps 1000,500,100,10,1
# sweep meanflow steps
uv run generate_sample.py -m meanflow --sweep_steps 1000,500,100,10,1

# ablation study: ddpm embedding
# !!!⚠️ In ddpm.yaml, please change 'time_embedding_type' # Options: sinusoidal, learned
uv run train.py -m ddpm
uv run generate_sample.py -m ddpm --num_inference_steps 1000

# ablation study: sweep ddim eta
uv run generate_sample.py -m ddim --num_inference_steps 1000 --sweep_eta 0,0.25,0.5,0.75,1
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

  <!-- GAN -->
  <tr>
    <td>GAN</td>
    <td>1</td>
    <td>0.0220</td>
    <td>0.6297</td>
  </tr>

  <!-- DDPM -->
  <tr>
    <td>DDPM</td>
    <td>1</td>
    <td>0.1242</td>
    <td>1.2773</td>
  </tr>
  <tr>
    <td>DDPM</td>
    <td>10</td>
    <td>0.1106</td>
    <td>1.2115</td>
  </tr>
  <tr>
    <td>DDPM</td>
    <td>100</td>
    <td>0.1238</td>
    <td>1.2745</td>
  </tr>
  <tr>
    <td>DDPM</td>
    <td>500</td>
    <td>0.1347</td>
    <td>1.3198</td>
  </tr>
  <tr>
    <td>DDPM</td>
    <td>1000</td>
    <td>0.1236</td>
    <td>1.2672</td>
  </tr>

  <!-- DDIM -->
  <tr>
    <td>DDIM</td>
    <td>1</td>
    <td>2.9254</td>
    <td>6.7016</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>10</td>
    <td>0.0863</td>
    <td>1.1714</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>100</td>
    <td>0.1332</td>
    <td>1.3351</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>500</td>
    <td>0.1182</td>
    <td>1.2516</td>
  </tr>
  <tr>
    <td>DDIM</td>
    <td>1000</td>
    <td>0.1236</td>
    <td>1.2672</td>
  </tr>

  <!-- MeanFlow -->
  <tr>
    <td>MeanFlow</td>
    <td>1</td>
    <td>0.0840</td>
    <td>1.0251</td>
  </tr>
  <tr>
    <td>MeanFlow</td>
    <td>10</td>
    <td>0.0863</td>
    <td>1.0267</td>
  </tr>
  <tr>
    <td>MeanFlow</td>
    <td>100</td>
    <td>0.0905</td>
    <td>1.0497</td>
  </tr>
  <tr>
    <td>MeanFlow</td>
    <td>500</td>
    <td>0.0874</td>
    <td>1.0300</td>
  </tr>
  <tr>
    <td>MeanFlow</td>
    <td>1000</td>
    <td>0.0857</td>
    <td>1.0457</td>
  </tr>
</table>


> Observation / Insight: GAN achieves the best scores (ED 0.022, WD 0.630), indicating it fits the checkerboard structure most effectively, though it may still risk mode dropping and should be verified with scatter/coverage plots.
DDPM’s ED/WD changes little from 10 to 1000 steps, suggesting the main bottleneck is the learned denoiser/score quality rather than the number of reverse steps.
DDIM shows a strong trade-off: 10 steps performs best (ED 0.086, WD 1.171), while 1-step collapses (ED 2.925, WD 6.702), consistent with large-step sampling being too aggressive without one-step-specific training.
MeanFlow is largely step-invariant (ED ≈ 0.084–0.091, WD ≈ 1.03–1.05) and competitive with DDIM(10), aligning with its design goal of high-quality few-step generation.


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
    <td>0.1275</td>
    <td>58.4644</td>
  </tr>
  <tr>
    <td>Sinusoidal Positional Embedding</td>
    <td>0.1240</td>
    <td>66.6073</td>
  </tr>
</table>

> Observation / Insight: 
> The ablation study reveals a trade-off between the two embedding strategies. The **Sinusoidal Positional Embedding** achieves a slightly better (lower) **Energy Distance (0.1240 vs. 0.1275)**, suggesting that the fixed, continuous inductive bias of sinusoidal embeddings helps the model capture the global distribution statistics and diversity more stably.
> Conversely, the **Learned Embedding** outperforms significantly on the **2-Wasserstein Distance (58.46 vs. 66.61)**. This indicates that allowing the model to learn flexible representations for each timestep may help it better minimize the specific transport cost and geometric alignment between the generated and target distributions, even if the global energy statistic is slightly marginally worse. Overall, while Learned Embeddings offer more flexibility, Sinusoidal Embeddings provide a robust baseline that is often preferred for its ability to generalize across continuous time steps.

#### DDIM
#Step: 1000
<table>
  <tr>
    <td>eta</td>
    <td>ED</td>
    <td>WD</td>
  </tr>
  <tr>
    <td>0</td>
    <td>0.4499</td>
    <td>37.5893</td>
  </tr>
  <tr>
    <td>0.25</td>
    <td>0.4499</td>
    <td>41.6519</td>
  </tr>
  <tr>
    <td>0.5</td>
    <td>0.3187</td>
    <td>14.4371</td>
  </tr>
  <tr>
    <td>0.75</td>
    <td>0.1948</td>
    <td>37.9476</td>
  </tr>
  <tr>
    <td>1</td>
    <td>0.1131</td>
    <td>49.0828</td>
  </tr>
</table>

> Observation / Insight: DDIM’s stochasticity (η) strongly affects sample quality, but the impact is **non-monotonic**. In our runs, **ED improves as η increases** (best at η=1), suggesting added noise helps recover diversity and reduces mode collapse in the learned distribution. However, **WD becomes extremely unstable and often worsens at higher η**, indicating samples may match global “energy” statistics while still being geometrically misaligned with the target under the optimal-transport metric. Overall, ED and WD capture different aspects of distribution matching, so η should be selected by jointly considering both metrics rather than ED alone.


### Learning Curve Analysis

In this section, you need to plot line charts for key metrics over time.

#### Training steps vs Training Loss: MSE
- GAN: 

| Discriminator Loss | Generator Loss |
| :---: | :---: |
| ![GAN Discriminator Loss](results/assets/gan_loss_d.png) | ![GAN Generator Loss](results/assets/gan_loss_g.png) |


- DDPM and Mean Flow: 
DDPM and Mean Flow Loss (Learned & Sinusoidal)

![DDPM Loss (Learned & Sinusoidal)](results/assets/ddpm_meanflow_loss.png)

> Observation / Insight: 
* **GAN (Stable Equilibrium):** The training is remarkably stable. The discriminator loss settles around **1.3**, which aligns closely with the theoretical equilibrium value ($\approx 1.38$). This suggests the generator is producing high-quality samples that the discriminator struggles to distinguish from real data.
* **DDPM (Embedding Equivalence):** There is **negligible difference** between the *Learned* and *Sinusoidal* positional embeddings. Both loss curves overlap perfectly and plateau around 0.45, indicating that the fixed sinusoidal embedding is sufficient and the added learnable parameters provide no distinct advantage for this dataset.


#### Per 100 epochs vs Energy Distance: 
- GAN: 

![GAN Training](results/gan_training/gan_ed_curve.png)


- DDPM: Learned and Sinusoidal

| Learned | Sinusoidal |
| :---: | :---: |
| ![DDPM Learned](results/ddpm_learned_training/ddpm_ed_curve.png) | ![DDPM Sinusoidal](results/ddpm_sinusoidal_training/ddpm_ed_curve.png) |

> Observation / Insight: 
> * **GAN (Oscillation):** The GAN metric fluctuates significantly (0.02–0.09) throughout training without a monotonic decrease. This noisy behavior reflects the adversarial instability where the generator constantly shifts its distribution to evade the discriminator rather than converging smoothly.
> * **DDPM (Rapid Convergence):** Both DDPM variants show a dramatic, exponential decay in Energy Distance, dropping from extremely high values (>15,000) to near zero within the first 2,000 epochs. This confirms that the diffusion process effectively and stably aligns the generated distribution with the real data distribution, unlike the erratic GAN behavior.

#### Per 100 epochs vs 2-Wasserstein Distance: 
- GAN: 

![GAN Training](results/gan_training/gan_wd_curve.png)

- DDPM: Learned and Sinusoidal

| Learned | Sinusoidal |
| :---: | :---: |
| ![DDPM Learned](results/ddpm_learned_training/ddpm_wd_curve.png) | ![DDPM Sinusoidal](results/ddpm_sinusoidal_training/ddpm_wd_curve.png) |

> Observation / Insight: 
> * **GAN (No Clear Trend):** Similar to the Energy Distance, the GAN's Wasserstein score oscillates (0.6–1.0) and lacks a clear downward trend after the initial phase. This indicates the model struggles to consistently minimize the transport cost to the true data manifold.
> * **DDPM (Consistent Minimization):** The DDPM models demonstrate a clear, consistent reduction in Wasserstein distance. While the *Sinusoidal* embedding shows slightly higher variance (spikes) in later epochs compared to the *Learned* embedding, both converge effectively, validating the stability of the diffusion training objective.


### Visualization

In this section, you will visualize the learned distributions through GIF animations and figures.

### GIF of training progression (learned distribution over epochs)

| GAN | DDPM |
| :---: | :---: |
| ![GAN Training](results/gan_training.gif) | ![DDPM Training](results/ddpm_training.gif) |


> Observation / Insight: The training dynamics illustrate a distinct contrast between the two architectures. The **GAN** progression exhibits characteristic volatility and oscillation; the distribution shifts aggressively as the generator attempts to outwit the discriminator, highlighting the unstable nature of the adversarial min-max game. In contrast, the **DDPM** shows a smooth, stable convergence. The distribution gradually evolves from an isotropic Gaussian noise state into the structured checkerboard pattern through the iterative reverse diffusion process, avoiding the erratic mode-shifting seen in the GAN.

### Figure of final learned distribution

| GAN | DDPM | DDIM |
| :---: | :---: | :---: |
| ![GAN Final](results/gan.png) | ![DDPM Final](results/ddpm.png) | ![DDIM Final](results/ddim.png) |

> Observation / Insight: 
> The final static comparisons demonstrate that the diffusion-based models (**DDPM** and **DDIM**) achieve significantly higher fidelity than the **GAN**.
> * **GAN:** While it successfully learns the general multi-modal structure, the output contains visible "leakage" (outliers) in the negative space (white squares) and exhibits slightly uneven density within the modes.
> * **DDPM & DDIM:** Both diffusion models capture the discontinuous ground truth distribution with high precision. They exhibit sharp boundaries with almost no points falling into the forbidden regions, and the density matching within the checkerboard squares is nearly indistinguishable from the ground truth. DDIM achieves comparable sample quality to DDPM, maintaining structural integrity.



📚 Notes
- Ensure your results are reproducible by fixing random seeds and clearly specifying configurations.
- All figures, tables, and experiment descriptions should be self-contained and interpretable without referring to external materials.
- Please maintain clarity and organization throughout your report and code structure.


