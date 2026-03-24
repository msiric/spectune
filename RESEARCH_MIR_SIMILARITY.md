# Music Information Retrieval: Audio-Based Similarity Search — Research Compilation

## Date: 2026-03-24
## Sources: Academic papers, GitHub repositories, production systems

---

## 1. Pre-Trained Audio Embedding Models for Music Similarity

### Essentia Discogs-EffNet
- **Architecture:** EfficientNet-B0 with penultimate dense layer + batch normalization
- **Dimensions:** 1,280-dimensional embeddings
- **Training data:** In-house dataset annotated with Discogs metadata
- **Training objective:** Two variants: (a) multi-label classification targeting 400 Discogs style labels; (b) contrastive learning grouping tracks by same artist, label, release, or segments of same track
- **Contrastive variants:** Separate models for artist similarity, label similarity, release similarity, and a multi-task model combining artist+track targets
- **Published:** ISMIR 2022 — "Music Representation Learning Based on Editorial Metadata from Discogs"
- **Availability:** Essentia model zoo, integrated into Essentia's TensorflowPredictEffnetDiscogs
- Sources: https://essentia.upf.edu/models.html, https://archives.ismir.net/ismir2022/paper/000099.pdf

### MAEST (Music Audio Efficient Spectrogram Transformer)
- **Architecture:** Transformer based on PaSST/DeiT, convolution-free, on mel-spectrograms
- **Training data:** In-house dataset with Discogs metadata
- **Training objective:** Supervised classification on Discogs style labels, with patchout for efficiency
- **Key finding:** Best representations are in middle transformer blocks, not final layer. ImageNet/AudioSet init and longer input (up to 30s) beneficial
- **Benchmark result:** Best performance among open models in music tagging on MTG-Jamendo and MagnaTagATune
- **Published:** ISMIR 2023
- Sources: https://github.com/palonso/MAEST, https://arxiv.org/abs/2309.16418

### MusicFM (Music Foundation Model)
- **Architecture:** Conformer-based encoder at 25Hz frame rate
- **Training objective:** Masked token prediction using BEST-RQ scheme
- **Training data:** MusicFM-FMA (8K hours, CC) and MusicFM-MSD (160K hours). MSD variant better
- **Downstream tasks:** Beat detection, chord recognition, structure analysis, key detection, tagging
- **Published:** ICASSP 2024
- Sources: https://github.com/minzwon/musicfm, https://arxiv.org/abs/2311.03318

### MULE (Musicset Unsupervised Large Embedding) — Pandora/SiriusXM
- **Architecture:** SF-NFNet-F0 (Normalizer-Free Net), 62.4M parameters
- **Training data:** Large-scale expert-annotated music dataset (proprietary Pandora data)
- **Training objective:** Both supervised and unsupervised variants explored
- **Key finding:** Supervised models on large expert-annotated music data achieve SOTA on broad MIR tasks. For unsupervised, restricting training to music domain is critical
- **Downstream tasks:** Genre, era, origin, mood, instrumentation, key, pitch, vocal, tempo, sonority
- **Published:** ISMIR 2022
- Sources: https://github.com/PandoraMedia/music-audio-representations, https://arxiv.org/abs/2210.03799

### CLMR (Contrastive Learning of Musical Representations)
- **Architecture:** SimCLR adapted for music, operates on raw time-domain audio
- **Training objective:** Self-supervised contrastive learning with audio augmentations
- **Key result:** With only 1% of labeled data, achieves similar scores to 100% labeled data
- **Published:** ISMIR 2021
- Sources: https://github.com/Spijkervet/CLMR, https://arxiv.org/abs/2103.09410

### CLAP (Contrastive Language-Audio Pretraining) — LAION
- **Architecture:** Two-tower (CLIP-style): text encoder + HTSAT audio encoder
- **Dimensions:** 512-dim joint embedding space
- **Training data:** LAION-Audio-630K (633K audio-text pairs)
- **Training objective:** Contrastive learning aligning audio and text
- **Key result:** Zero-shot 89.1% on ESC-50
- **Music variant:** `laion/larger_clap_music` on HuggingFace
- **Published:** ICASSP 2023
- Sources: https://github.com/LAION-AI/CLAP

### MusiCNN
- **Architecture:** Musically-motivated CNN: front-end + densely connected mid-end + temporal-pooling back-end
- **Dimensions:** 200-dim embeddings
- **Training data:** MagnaTagATune (~19K songs) and Million Song Dataset (~200K songs)
- **Key result:** MSD-MusiCNN achieves 88.01 ROC-AUC / 28.90 PR-AUC
- **Published:** 2019
- Sources: https://arxiv.org/abs/1909.06654

### VGGish (Google)
- **Architecture:** VGG-A (11 layers), 128-dim embeddings
- **Training data:** AudioSet (2M+ clips)
- Sources: https://github.com/tensorflow/models/blob/master/research/audioset/vggish/README.md

### YAMNet (Google)
- **Architecture:** MobileNet_v1, 1,024-dim embeddings
- **Training data:** AudioSet
- Sources: https://github.com/tensorflow/models/tree/master/research/audioset/yamnet

### OpenL3
- **Architecture:** 30 layers (16 learnable), 6,144-dim per frame (configurable to 512)
- **Training data:** AudioSet videos, self-supervised Audio-Visual Correspondence
- **Published:** ICASSP 2019
- Sources: https://github.com/marl/openl3

### PaSST (Patchout faSt Spectrogram Transformer)
- **Architecture:** Vision Transformer for audio, with Patchout (dropping patches during training)
- **Key result:** SOTA AudioSet in <2 days on single consumer GPU
- **Published:** Interspeech 2022
- Sources: https://github.com/kkoutini/PaSST, https://arxiv.org/abs/2110.05069

### Google MuLan (NOT open source)
- **Architecture:** Two-tower joint audio-text embedding
- **Training data:** 44M music recordings (370K hours) with text annotations
- **Production use:** Backbone for MusicLM
- **Published:** ISMIR 2022
- Sources: https://arxiv.org/abs/2208.12415

### Jukebox (OpenAI)
- **Architecture:** Multi-scale VQ-VAE (8x, 32x, 128x compression) + autoregressive Transformers
- **Training data:** 1.2M songs with lyrics/metadata
- **Limitations:** Extremely compute-heavy; generative model, not designed as embedding extractor
- **Published:** 2020
- Sources: https://arxiv.org/abs/2005.00341

### Key Benchmark Finding (2025)
**No single model consistently leads across all settings.** MAEST leads on generic tag datasets;
CLAP and MERT lead on expert-annotated musical features. Optimal model depends on specific task.
- Source: https://arxiv.org/html/2509.06936

### January 2026: Interpretable Perceptual Music Similarity
Vohra & Akama: instrument-aware similarity using source separation + linear optimization on ABX
listening test data. CLAP and MuQ-MuLan offer comparable perceptual alignment without fine-tuning.
Disentangles similarity via weighted sum of instrument-wise similarities.
- Source: https://arxiv.org/abs/2601.19109

---

## 2. Post-Processing and Re-Ranking Techniques

### MMR (Maximal Marginal Relevance)
- Carbonell & Goldstein, 1998, CMU
- `lambda * Sim(item, query) - (1-lambda) * max(Sim(item, already_selected))`
- Typical lambda for music: 0.7 (relevance-leaning)
- No published music-specific MMR papers, but widely applicable
- Source: https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf

### Reciprocal Rank Fusion (RRF)
- `score(d) = sum(1 / (k + rank_i))`, k typically 60
- No score normalization needed — only uses rank positions
- MMMORRF (2025): modality-aware weighted RRF for multimedia search including audio
- Source: https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf

### Disentangled Multidimensional Metric Learning
- ISMIR 2020: Conditional Similarity Networks with triplet loss
- Creates separate embedding sub-spaces for genre, mood, instrumentation, tempo
- Enables re-ranking along specific perceptual dimensions
- Source: https://arxiv.org/pdf/2008.03720

### Cross-Encoder Re-Ranking
- **Gap in the literature.** Mature for text retrieval, unexplored for audio
- A cross-encoder processing two spectrograms jointly to predict similarity is an open research opportunity

---

## 3. Self-Hosted Music Similarity Tools

### AudioMuse-AI
- **Models:** MusiCNN ONNX (200-dim) + LAION CLAP for text matching + Distilled CLAP (DCLAP)
- **Search:** Voyager index (fast ANN) on 200-dim MusiCNN. 99% recall for top-100
- **Additional:** Tempo, energy, key/scale extraction; mood labels; evolutionary clustering (K-Means, DBSCAN, GMM); UMAP visualization
- **Artist similarity:** GMM per artist with precomputed nearest-neighbor indices
- **Integrations:** Jellyfin, Navidrome, LMS, Emby
- Sources: https://github.com/NeptuneHub/AudioMuse-AI

### bliss-rs / bliss-audio
- **Architecture:** Rust, uses aubio for spectral/timbral analysis
- **Features:** Tempo, timbre (MFCCs), loudness → flat f32 array
- **Similarity:** Euclidean distance. Also supports Mahalanobis distance with metric learning from user preferences
- **Performance:** ~2 hours for 25K tracks
- **Integrations:** MPD (blissify), LMS
- Sources: https://github.com/Polochon-street/bliss-rs

### Musly
- **Architecture:** C/C++. 25 MFCCs per song, summarized as single Gaussian
- **Distance:** Jensen-Shannon divergence. Mutual Proximity normalization to reduce hubness
- **Limitation:** MFCC-only — no rhythm, pitch, or melody
- Sources: https://www.musly.org/about.html, https://github.com/dominikschnitzer/musly

### CDrummond music-similarity
- **Multi-analyzer:** Wraps Bliss, Essentia, and Musly with configurable weighting
- **Performance:** Bliss ~2h/25K, Essentia ~20h/25K, Musly ~1h/25K
- Sources: https://github.com/CDrummond/music-similarity

### Cyanite.ai (Commercial, not self-hosted)
- **Approach:** Audio-only, CNNs on spectrograms
- **Tagging:** 1,500+ genres/subgenres, 40+ instruments, mood, tempo, key, energy, vocals
- **Text search:** Transformer-based trained on music reviews
- Sources: https://cyanite.ai/

---

## 4. Evaluation Methodologies

### Standard Benchmarks
| Dataset | Size | Use |
|---------|------|-----|
| MagnaTagATune | ~19K clips | Auto-tagging, embedding eval |
| Million Song Dataset | ~200K songs | Tagging, recommendation |
| MTG-Jamendo | 55K tracks (CC) | Auto-tagging benchmark |
| FMA | 106K tracks, 8K hours | Foundation model training |
| Spotify Million Playlist | 1M playlists | Playlist continuation |
| MGPHot | Expert-annotated features | Fine-grained embedding eval |

### Metrics
- **Auto-tagging:** ROC-AUC, PR-AUC
- **Playlist continuation:** R-Precision, NDCG, Clicks
- **Cover song ID:** Mean Average Precision (MAP)
- **Embedding quality:** Linear probe (HEAR benchmark)
- **Similarity:** Spearman's ρ between model and human judgments

### Human Evaluation
- **ABX tests:** Judge which of B or X is more similar to A (Vohra & Akama 2026)
- **Inter-rater agreement is infamously low** for music similarity
- **Fundamental challenge:** "It is not immediately clear how to obtain ground truth for music similarity, since it is a naturally subjective phenomenon" — Columbia ISMIR 2003

### mir_ref Framework (NeurIPS 2023)
Standardized embedding evaluation across MIR tasks. Addresses fragmentation in preprocessing, models, data, and metrics.
- Source: https://github.com/chrispla/mir_ref

---

## 5. Multi-Modal and Hybrid Approaches

### Feature Fusion Strategies
- **Late fusion:** Compute similarity from each model independently, combine scores. Advantage: models pretrained and frozen
- **Attention-based fusion:** Learn which features/modalities matter. ISMIR 2023: outperforms concatenation
- **Disentangled spaces:** Binary masks activate specific dimensions for targeted queries ("similar drums but different genre")

### Handcrafted Features + Neural Embeddings
**Key finding (2023):** "Handcrafted embeddings like pitch and timbre-based features cannot beat
a fully end-to-end neural representation alone, but adding these together with end-to-end
embedding helps significantly improve performance"
- Source: https://arxiv.org/html/2309.08751v2

### Production Hybrid Systems
**Spotify:** Combines collaborative filtering + CNN audio features + NLP text analysis.
Dieleman (2014): trained CNNs to predict CF latent factors from spectrograms — bridges
the content-CF gap.

**CDrummond music-similarity:** Practical hybrid combining Bliss (handcrafted), Essentia
(neural), and Musly (MFCC Gaussians) with configurable weighting.

---

## 6. Similarity vs. Recommendation

| Aspect | "Sounds like" (content-based) | "You might also like" (collaborative) |
|--------|-------------------------------|---------------------------------------|
| Signal | Audio features, embeddings | User behavior (plays, skips, playlists) |
| Cold-start | Works immediately | Requires interaction history |
| Serendipity | Low — finds acoustically similar | Higher — can surface surprising picks |
| Depth | Surface features (timbre, rhythm) | Deeper taste patterns |

**Key evidence:** Neural embeddings (CLAP, Discogs-EffNet) capture more than surface timbre —
they encode genre, mood, and semantic content. Multiple models capture different facets, so
fusing them outperforms any single model.

**Dieleman/Spotify (NeurIPS 2013):** Foundational work bridging content and CF — train CNN to
predict collaborative filtering latent factors from audio spectrograms.

---

## Summary: Actionable Findings for Sonic

1. **No single best embedding model.** The 2025 MGPHot benchmark confirms this.
   Multi-model fusion is the evidence-based approach.

2. **Discogs-EffNet contrastive variants** are the most directly relevant pre-trained
   models for "sounds like" — literally trained on artist/label/release similarity objectives.
   Available in Essentia. 1,280-dim. This is our #1 model to test next.

3. **AudioMuse-AI uses MusiCNN (200-dim)** — a relatively old, low-dimensional model.
   More recent models (Discogs-EffNet, MAEST) would likely outperform it.

4. **RRF is the lowest-risk fusion strategy** — no learned parameters, just rank-based
   merging of multiple result lists.

5. **Handcrafted features + neural embeddings > either alone** (2023 study).
   This validates our tempo/energy/brightness pipeline.

6. **Human similarity evaluation is inherently subjective.** Inter-rater agreement is
   low. This explains why our ratings (Mario vs brother) sometimes diverge and why
   a 3.0 mean may be closer to the achievable ceiling than we think.

7. **bliss-rs metric learning** (Mahalanobis distance from user preferences) is a
   lightweight personalization approach worth exploring.

8. **The Vohra & Akama 2026 paper** on instrument-aware similarity via source
   separation + linear optimization is directly relevant to our per-stem vision.
