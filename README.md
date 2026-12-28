# SafeNest

**Generative AI midterm · December 2026 · Chen Ben Hayun and Shay Cohen**

[Presentations](Slides/) · [Experiment notebook](notebooks/SafeNest-Midterm.ipynb)

SafeNest explores whether an image classifier can help a human reviewer find potentially harmful interactions in kindergarten footage. A single frame can make a hug look like a restraint. We measure both missed events at the frame level and the workload created by false alarms.

**Research question**  
Can fine-tuning a pretrained violence classifier with synthetic adult–child images improve its ability to detect signs of violence against children in individual frames?

The midterm establishes an adult baseline and tests image editing. Performance on children remains unknown.

```mermaid
flowchart LR
    A[Video] --> B[RGB frame]
    B --> C[Frozen SigLIP 2 encoder]
    C --> D[Logistic regression]
    D --> E{Score above threshold?}
    E -->|Yes| F[Human review]
    E -->|No| G[No alert]
```

## Data and labels

We used camera 1 from [AIRTLab](https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos) ([dataset paper](https://doi.org/10.1016/j.dib.2020.106587)). Adults staged the interactions. The notebook downloads the data and records the repository revision. Consult the source terms before redistributing footage or edited frames.

Clip labels describe the entire scene. We annotated sampled frames individually because a violent clip can include quiet moments. For example, S05 frame 26 was labeled nonviolent.

| Set | Scenes | Sampled frames | Violent | Nonviolent | Excluded |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · Pilot | 10 | 100 | 40 | 53 | 6 unclear, 1 missing |
| B · New scenes | 60 | 180 | 57 | 109 | 14 unclear |

Set A contains 1,473 source frames at 30 fps. We sampled ten frames per clip for annotation. Set B uses three per clip from 60 different scenes. Both sets share the recording environment and some actors.

## Midterm results

| Model | Evaluation | Accuracy | Violent frames detected | False alarms |
| --- | --- | ---: | ---: | ---: |
| [ViT 1](https://huggingface.co/jaranohaal/vit-base-violence-detection) | A | 44.1% | 38/40 | 50/53 |
| [ViT 2](https://huggingface.co/locih/violence_classification) | A | 59.1% | 3/40 | 1/53 |
| [SigLIP 2](https://huggingface.co/timm/ViT-B-16-SigLIP2) + logistic regression | A, five-fold cross-validation | 91.4% | 37/40 | 5/53 |
| SigLIP 2 + logistic regression | B, trained on A only | 77.1% | 53/57 | 34/109 |

Both pretrained ViTs used a fixed 0.50 threshold. We interpreted ViT 2's unsafe class as a proxy for violence. Both flagged a hug in S07 frame 75 and missed a partly obscured interaction in S06 frame 137.

We trained a class-balanced logistic regression classifier on frozen SigLIP 2 embeddings. Each pilot fold held out entire clips. Thresholds were selected within the training data to target roughly 90% recall. We used A for model selection, then fitted the classifier and selected its threshold on A before evaluating B.

On new scenes, recall reached **93.0%**, but **31.2%** of nonviolent frames triggered an alert. The notebook also explores cross-validation on combined data in experiment C. Those estimates are separate from the held-out B result.

## Run in Google Colab

1. Download the [notebook](notebooks/SafeNest-Midterm.ipynb) and open it in [Colab](https://colab.research.google.com/) using **File → Upload notebook**.
2. Select **Runtime → Change runtime type → T4 GPU**. Internet access is needed for dependencies, video data and model weights.
3. Select **Runtime → Run all**. The installation cell sets up dependencies. Keep the default settings for the full scan and GPU image generation. Manual review is optional because the original annotations are embedded.
4. Download `SafeNest_results.zip` from the Files panel before disconnecting. Start with `all_metrics.csv` for scores, `sample_labels.csv` for annotations and `runtime.json` for environment details.

## Synthetic data and next steps

We used Stable Diffusion 1.5 Inpainting to replace one adult in the S07 hug with a child while preserving the other adult's hand. Four of five edits had distorted anatomy. Seed 25 awaits a second review. No edit from this trial entered classifier training.

Next, review edits from more source scenes and compare training with and without synthetic examples on the same held-out scenes. Keep all variants of each source scene in one split. A single annotator, limited settings and ambiguous poses constrain interpretation. An alert requires human assessment.
