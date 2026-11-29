# City Morphology

**Can a neural network learn what a street pattern *is*, without ever being told?**

This project trains a convolutional network on 1 km street-network crops from 57 cities around the world. It never sees a city name, a label or a hand-made feature, only black-and-white drawings of streets. Each place gets turned into a 256-number *fingerprint* (an embedding). Places with similar street patterns should end up with similar fingerprints, even when they're on different continents.

The repo has two parts:

- **`training/`** — the notebook that trains the model with self-supervised contrastive learning.
- **`eyetest/`** — a [Streamlit](https://github.com/carlosmetta/City-morphology) app for checking, by eye and by measurement, whether the fingerprints actually capture morphology. The core question it asks: *does a grid query return grids from other cities?*

![Query crops from three held-out cities and their five most similar places in other cities](docs/hero_neighbours.png)

*Three places from cities the model never saw during training, and the five places in **other** cities whose fingerprints are closest. A Phoenix grid finds Chicago and Manhattan grids. A tilted Kyoto grid finds grids at many angles, because the model ignores compass direction. A Bologna motorway interchange finds interchanges in Istanbul, Shenzhen and Chongqing. These three queries were selected as clear examples; the app lets you try any of the 17,453 places.*

---

## Contents

1. [Quick start](#quick-start)
2. [Repository layout](#repository-layout)
3. [How the ML works](#how-the-ml-works)
   - [The idea in one paragraph](#the-idea-in-one-paragraph)
   - [Step 1: street data](#step-1-street-data)
   - [Step 2: turning streets into geometry](#step-2-turning-streets-into-geometry)
   - [Step 3: choosing where to look (anchors)](#step-3-choosing-where-to-look-anchors)
   - [Step 4: drawing a crop (the rasterizer)](#step-4-drawing-a-crop-the-rasterizer)
   - [Step 5: making training pairs](#step-5-making-training-pairs)
   - [Step 6: augmentation](#step-6-augmentation)
   - [Step 7: the network](#step-7-the-network)
   - [Step 8: the loss (NT-Xent / InfoNCE)](#step-8-the-loss-nt-xent--infonce)
   - [Step 9: optimisation](#step-9-optimisation)
   - [Step 10: validation on unseen cities](#step-10-validation-on-unseen-cities)
   - [Step 11: from model to map (inference)](#step-11-from-model-to-map-inference)
   - [Step 12: analysing the embedding space](#step-12-analysing-the-embedding-space)
4. [Morphology measurements](#morphology-measurements)
5. [Results](#results)
6. [Using the eye-test app](#using-the-eye-test-app)
7. [Reproducing everything](#reproducing-everything)
8. [Limitations and caveats](#limitations-and-caveats)
9. [Data and licence](#data-and-licence)

---

## Quick start

```bash
git clone https://github.com/carlosmetta/City-morphology.git
cd City-morphology/eyetest
pip install -r requirements.txt
streamlit run app.py
```

Everything the app needs is included: the trained model, the pre-computed embeddings and the street geometry of all 57 cities. A GPU isn't required. The app only runs the model when you click a spot that isn't already on the pre-computed grid.

![The eye-test app, Neighbours view](docs/app_neighbours.png)

---

## Repository layout

```
City-morphology/
├── training/
│   ├── Train.ipynb            # the full training run, with its original outputs
│   └── requirements.txt
└── eyetest/
    ├── app.py                 # Streamlit app: 8 views for inspecting the embeddings
    ├── common.py              # geometry, rasterizer, metrics, model — shared code
    ├── embed_grid.py          # offline: sample every city on a grid, render, embed
    ├── make_citymaps.py       # offline: draw each city's street map as a PNG backdrop
    ├── requirements.txt
    ├── model/
    │   └── cities_57_deep_best.pt   # trained weights (best validation epoch)
    └── data/
        ├── embeddings.npz     # 17,453 fingerprints + city, position, thumbnail
        ├── morph.npz          # cached morphology measurements (rebuilt if missing)
        ├── geom_<city>.npz    # street segments per city (57 files)
        └── citymaps/<city>.png  # street-map backdrops (57 files)
```

---

## How the ML works

### The idea in one paragraph

Nobody has labelled the world's neighbourhoods as "grid", "organic", "cul-de-sac suburb" and so on, and any such labels would be subjective. So the model is trained on a task that needs no labels. It's shown two views of *the same place*, shifted by a few hundred metres and randomly rotated and mirrored, mixed in with 254 views of *other places*. It must work out which view belongs with which. The only way to do this reliably is to notice the properties of a street pattern that survive shifting and rotating: block size, how streets meet, how curvy they are, how dense and how regular. Those properties are exactly what urban morphology is about. This approach is called **self-supervised contrastive learning**, and the specific recipe follows [SimCLR](https://arxiv.org/abs/2002.05709) (Chen et al., 2020).

```mermaid
flowchart LR
    A[OSM street graph] --> B[Straight segments<br/>in metres]
    B --> C[Anchor points<br/>Poisson-disk]
    C --> D[Pair: anchor + point<br/>100–400 m away]
    D --> E[Clip 1 km disk<br/>rotate / mirror]
    E --> F[Rasterize<br/>112×112 px]
    F --> G[ResNet-18]
    G --> H[256-d embedding]
    H --> I[Projection head<br/>128-d]
    I --> J[NT-Xent loss]
    H -. after training .-> K[Fingerprint used<br/>in the app]
```

### Step 1: street data

The street networks come from [OpenStreetMap](https://www.openstreetmap.org) via [OSMnx](https://github.com/gboeing/osmnx) 2.1.1:

- `network_type="drive"` — streets a car can use. Footpaths, cycle paths and service alleys are not included (see [Limitations](#limitations-and-caveats)).
- A square of 4–12 km around each city centre, so each city covers roughly 10–24 km per side.
- 57 cities chosen to span very different traditions: planned grids (Manhattan, Chicago, Barcelona), medieval cores (Bologna, Naples, Marrakech), new towns (Milton Keynes, Brasília, Chandigarh, Canberra), car-oriented sprawl (Phoenix, Los Angeles), dense informal fabric (Cairo, Lagos, Mumbai, Kathmandu) and many others.

The raw graphs (~400 MB of pickles) aren't in the repo. Only the simplified geometry derived from them is (see next step).

### Step 2: turning streets into geometry

A street graph is a set of intersections (nodes) connected by streets (edges), and each edge can bend along a polyline. For learning and for fast cropping, the graph is flattened into the simplest possible form: a list of straight segments, each just a start point `P0` and an end point `P1`. This is done by `flatten()` in `embed_grid.py` and by the `Geom` class in the notebook:

1. **Project** the graph to a metric coordinate system (UTM), so distances are in metres and a 1 km crop is a true 1 km everywhere on Earth.
2. **Make it undirected.** OSM stores a two-way street as two edges, one per direction. If they weren't merged, two-way streets would be drawn twice and every density measurement would be inflated.
3. **Break every polyline into straight pieces.** A curved street with 10 vertices becomes 9 segments.

The resulting arrays are saved as `geom_<city>.npz`. A city ranges from about 24,000 segments (Mumbai) to 222,000 (Los Angeles).

**Spatial index.** To cut out a crop quickly, segments are filed into a grid of 500 m cells by their midpoint. A crop lookup only checks nearby cells. The search radius is widened by the longest half-segment in the city, so a long segment whose midpoint is in a far cell but whose end pokes into the crop is never missed. Candidates are then clipped *exactly* at the circle by solving the line–circle intersection (a quadratic in the segment parameter *t*). Streets inside the crop are cut cleanly at its edge rather than dropped or kept whole.

### Step 3: choosing where to look (anchors)

Training needs a supply of places to sample from. Picking random points would clump some areas and leave gaps in others. Instead, the notebook uses **Poisson-disk sampling** (Bridson's algorithm): points are scattered so that no two are closer than 800 m, which covers each city evenly.

- Four independent Poisson sets with different seeds are pooled, giving more variety in exact positions.
- Points are kept at least 900 m from the edge of the data (500 m crop radius + 400 m maximum shift), so both crops in a training pair always fall inside the area that was downloaded.
- **The only content filter:** a crop must contain at least 3 km of street. This removes water, parks, airports and empty land, where the "pattern" would just be blank space.

This produces 200–1,900 anchors per city, depending on its size.

### Step 4: drawing a crop (the rasterizer)

The network sees images, so each crop is drawn as a picture:

| Setting | Value | Meaning |
|---|---|---|
| Crop shape | Disk, radius 500 m | 1 km across |
| Image size | 112 × 112 px | ~8.9 m per pixel |
| Channels | 1 | 1.0 = street, 0.0 = empty |

**Why a disk and not a square?** A square has corners, and rotating it changes what's inside. A disk contains the same streets whatever the rotation, so rotation augmentation (Step 6) never adds or removes content. It only turns it.

**How lines are drawn.** `raster()` in `common.py` walks along every segment in steps of half a pixel and "splats" each sample point onto its four surrounding pixels with bilinear weights. This produces anti-aliased lines with no jagged staircase, so a diagonal street looks the same as a horizontal one. The lines are then thickened slightly: each pixel takes a fraction of its brightest neighbour. This gives a stroke about 1.4 px wide, enough for the network to see thin streets after its first downsampling layer.

The rasterizer is fully vectorised in NumPy (no Python loop over segments), which matters because training draws 256 fresh images every step.

### Step 5: making training pairs

Each training example is a pair built fresh every time:

1. Pick a city uniformly at random. Big cities don't dominate just because they have more anchors.
2. Pick one of that city's anchors uniformly at random: this is crop **A**.
3. Move a random distance between **100 and 400 m** in a random direction: this is crop **B**.
4. Render both crops with independent augmentations.

A and B are the **positive pair**: "the same neighbourhood, seen from a slightly different spot". Because the offset is re-drawn every time an anchor is used, the model never sees exactly the same pair twice.

A batch holds 128 pairs, so 256 images. For each image, its partner is the one positive. The other 254 images in the batch, from other places and usually other cities, are its **negatives**.

**Why 100–400 m?** The shift sets how hard the task is and what the model learns. Too small, and the two crops are nearly identical, so the model can match them pixel by pixel without understanding anything. Too large, and they may be in different neighbourhoods, so the model is asked to match things that genuinely aren't alike. At these distances the two 1 km disks still share part of their area (see the table below), but the parts that differ force the model to also rely on the general character of the fabric.

| Offset | Shared area of the two crops |
|---|---|
| 100 m | ~87% |
| 250 m | ~69% |
| 400 m | ~51% |

### Step 6: augmentation

Each crop independently gets:

- **Mirror** with probability 0.5 (flip east–west).
- **Rotation** by a uniformly random angle, 0–360°.

Both are applied to the **vector geometry before drawing**, not to the finished image. Rotating a bitmap blurs and resamples lines. Rotating coordinates and then drawing gives perfectly crisp lines at any angle, so the network can't use resampling artefacts as a hint.

**What this teaches the model.** Because A and B are rotated and mirrored differently, the model can't solve the task using compass direction ("streets run north–south here"). It has to describe the pattern in a way that doesn't depend on which way is up. The fingerprint is therefore designed to be (approximately) rotation- and mirror-invariant: a grid tilted 30° and the same grid aligned to north should land in the same place. Note this means absolute street *orientation* isn't encoded, but how *varied* the orientations are (orientation entropy, see below) is.

### Step 7: the network

The architecture follows SimCLR: a **backbone** that turns an image into features, an **embedding** layer that produces the fingerprint, and a small **projection head** used only by the training loss.

```
image (1×112×112)
  │
  ▼
ResNet-18 backbone            trained from scratch; conv1 changed to 1 input channel;
  │                           final classification layer removed
  ▼
512-d feature
  │
  ▼
Linear 512→256 + BatchNorm    ◄── the EMBEDDING (the fingerprint used everywhere)
  │
  ▼
ReLU → Linear 256→256 → ReLU → Linear 256→128 → L2-normalise
  │
  ▼
128-d projection              ◄── used only by the loss, thrown away after training
```

- **ResNet-18**, about 11.4 M parameters in total. It's a standard, well-understood convolutional network whose stacked layers build up from local patterns (line pieces, corners, junctions) to larger ones (blocks, grid regularity, superblocks).
- **Trained from scratch** (`weights=None`). ImageNet pre-training is tuned to colour photos of objects, and these are single-channel line drawings. The first layer is rebuilt to take one channel instead of three.
- **The projection head is discarded after training.** This is a known result from the SimCLR paper: the loss pushes the last layers to throw away information that doesn't help *this particular task*. The layer just before the head keeps a richer, more general description. So the app uses the 256-d embedding (`project=False` in `common.py`), not the 128-d projection.

### Step 8: the loss (NT-Xent / InfoNCE)

The loss is **NT-Xent** (normalised temperature-scaled cross-entropy), also known as InfoNCE. For a batch of 2N = 256 projected, L2-normalised vectors **z**:

1. Compute the cosine similarity between every pair of images: a 256 × 256 matrix. Because the vectors are unit length, this is just the dot product.
2. Divide by the **temperature** τ = 0.1.
3. Set the diagonal to −∞ (an image may not pick itself).
4. Treat each row as a 255-way classification problem: *"which of the other 255 images is my partner?"* Apply standard cross-entropy with the true partner as the target.

In formula form, for an image *i* whose partner is *j*:

```
loss_i = −log  exp(sim(z_i, z_j) / τ)  /  Σ_{k ≠ i} exp(sim(z_i, z_k) / τ)
```

The loss is averaged over all 256 images, so each pair is scored from both sides.

**What the temperature does.** Dividing by 0.1 multiplies similarities by 10 before the softmax. This sharpens the competition: the loss concentrates on the *hard negatives*, the other places that currently look most like the anchor. It pays little attention to the easy ones. That pushes the model to make fine distinctions, such as "regular grid with 100 m blocks" vs "regular grid with 200 m blocks", rather than only the crude ones.

**Accuracy.** Alongside the loss, the notebook tracks top-1 accuracy: the fraction of images whose most similar other image is their true partner. Random guessing would give 1/255 ≈ **0.39%**.

### Step 9: optimisation

| Setting | Value |
|---|---|
| Optimiser | AdamW, learning rate 1e-3, weight decay 1e-4 |
| Schedule | One-cycle: warm up over the first 10% of steps, then anneal down |
| Batch | 128 pairs (256 images) |
| Length | 50 "epochs" × 50 steps = 2,500 steps (~320,000 pairs) |
| Seed | 0 |
| Hardware | Apple Silicon (MPS), ~46 s per epoch, 38.5 min total |

An "epoch" here is a fixed block of 50 steps, not a pass over a dataset. Pairs are generated on the fly with fresh offsets and augmentations, so there's no fixed dataset to pass over and the model effectively never sees the same image twice. This is a strong guard against memorisation.

### Step 10: validation on unseen cities

Three cities are **held out completely**: **Phoenix**, **Bologna** and **Kyoto**. No crop from them is ever used in training. They were chosen to be very different: a car-oriented American grid, a medieval Italian core and a historic Japanese grid city. Training uses the other 54.

After each epoch, each validation city is scored **on its own**. Four batches are drawn with fixed seeds, so every epoch is scored on exactly the same images. All 255 candidates in a validation batch come from *the same city*. This is deliberately harder than training, where negatives come from many cities: the model can't tell pairs apart by "this looks like Kyoto, that looks like Phoenix". It has to tell apart places *within* one city it has never seen.

The checkpoint with the best mean validation accuracy is saved as `cities_57_deep_best.pt`, along with its epoch, per-city scores, crop settings and the train/validation city lists.

### Step 11: from model to map (inference)

After training, `embed_grid.py` produces the fingerprints the app uses:

1. Lay a **regular grid with 750 m spacing** over each city, keeping points whose full 1 km disk fits inside the data.
2. Keep only points with at least 3 km of street (the same filter as training).
3. Render each point **with no rotation, no mirror and no random shift**. At evaluation time everything must be deterministic, so the same place always gets the same fingerprint.
4. Run the network with `project=False` to get the 256-d embedding, and **L2-normalise** it to unit length.

This gives **17,453 places** across the 57 cities. They're saved in `embeddings.npz` together with each place's city, coordinates in metres and the 112 × 112 thumbnail the model saw.

**Similarity.** Because every fingerprint has length 1, the similarity of two places is simply their dot product: the **cosine similarity**, from −1 (opposite) to 1 (identical). Finding the places most like a query is one matrix–vector product over all 17,453 fingerprints, which is instant.

The app and the notebook share the exact same geometry, rasterizer and network code (`common.py` mirrors the notebook). Re-rendering stored grid points reproduces the stored thumbnails pixel for pixel, and re-embedding them reproduces the stored fingerprints (cosine > 0.99999).

### Step 12: analysing the embedding space

A 256-dimensional space can't be looked at directly, so the app uses standard tools to summarise it:

- **PCA** (principal component analysis). Finds the directions along which fingerprints vary most. The first 50 components hold almost all the variance, so they're used as a compact version of the space. Each principal axis can then be correlated with real street measurements (*📖 Interpret* view) to see what it encodes, for example whether "PC1" tracks block size or intersection density.
- **t-SNE.** A non-linear 2-D map that keeps similar places close together. Run on a random subsample, on top of PCA-50 (the usual recipe). Only local groupings in a t-SNE plot are meaningful. Distances between far-apart clusters and cluster sizes aren't.
- **k-means clustering.** Groups places into *k* street "types" (8 by default, adjustable). Clustering runs in the PCA-50 space for speed, and cluster centres are then computed in the full 256-d space. Each cluster is automatically described in words from its two strongest deviations from the average morphology (e.g. "short blocks · crossroads").

![t-SNE map of 5,000 places coloured by k-means cluster](docs/app_tsne.png)

*t-SNE map of 5,000 places, coloured by k-means cluster (Latent map view). The red star marks the currently selected place.*

![Cluster summary and morphology fingerprints](docs/app_clusters_table.png)

*Clusters view. Each of the 8 clusters contains places from 42–57 of the 57 cities, and no city makes up more than 27% of any cluster: the clusters group street types, not cities. The heatmap shows how each cluster's average measurements differ from the overall average (in standard deviations).*

![Example places closest to each cluster centre](docs/app_clusters_gallery.png)

*The six places closest to each cluster's centre: organic fabric with T-junctions, dense irregular fabric, aligned grids and very dense fabric, each drawn from many different cities.*

![Correlation between PCA axes and street measurements](docs/app_pca_axes.png)

*Interpret view: correlation between the first 8 principal axes of the embedding space and the six street measurements. PC1 tracks street density (r = −0.68), PC2 intersection density, PC3 crossroads vs T-junctions and orientation entropy. The model was never given these measurements; it discovered axes that line up with them.*

---

## Morphology measurements

To check whether the fingerprints mean something, every crop is also measured directly from its geometry, with no neural network involved (`metrics()` in `common.py`). If the model has learned morphology, places with similar fingerprints should also have similar measurements.

| Measurement | How it's computed | Reading |
|---|---|---|
| `road_density` | Total street length ÷ crop area (π × 0.5² ≈ 0.785 km²) | km of street per km². How much fabric is packed in. |
| `intersection_density` | Points where 3+ segment ends meet, ÷ crop area | Junctions per km². The standard walkability proxy. |
| `mean_street_m` | Total street length ÷ number of intersections | Metres of street per junction. A stand-in for block size. |
| `street_len_cv` | Standard deviation ÷ mean of segment lengths | 0 = all segments the same length (metronomic). High = ad hoc. |
| `four_way_ratio` | Crossroads (4+ ways) ÷ (crossroads + T-junctions) | Planned grids score high, organic fabric low. |
| `orient_entropy` | Shannon entropy of street bearings, see below | 0 = every street on one bearing, 1 = all bearings equally used. |

**Intersections.** Segment endpoints are rounded to the nearest metre and counted. Points shared by exactly two segments are just bends in a street. Points shared by three or more are junctions.

**Orientation entropy.** Each segment's bearing is taken modulo 180° (a street running north is the same as one running south). The bearings go into 36 bins of 5°, each segment weighted by its length. The Shannon entropy of this histogram is divided by its maximum, ln(36), so the result runs from 0 to 1. A perfect grid has nearly all its length in two bins and scores low. A medieval core spreads across all bins and scores near 1. This follows the approach popularised by Geoff Boeing's work on [street network orientation](https://doi.org/10.1007/s41109-019-0189-1).

Note that `street_len_cv` and `mean_street_m` work on straight *segments* from Step 2, so a curved street counts as several short pieces. They're best read as relative measures, comparing places with each other.

![Morphology view: neighbours vs a random group](docs/app_morphology.png)

*Morphology view for the Phoenix query. Its five cross-city neighbours plus the query vary far less than a random group of six places on every measurement: "std ratio" is the neighbours' spread divided by the random group's spread, so values below 1 mean the neighbours are measurably alike.*

---

## Results

Final run (`cities_57_deep`), best checkpoint at epoch 48 of 50:

| | Top-1 accuracy | Chance |
|---|---|---|
| Training (54 cities, mixed batches) | 85.7% (final epoch) | 0.39% |
| **Validation, mean of held-out cities** | **47.9%** | 0.39% |
| — Phoenix | 62.4% | |
| — Kyoto | 44.6% | |
| — Bologna | 36.6% | |

How to read this: shown a crop from a city it has never seen, the model picks out its true partner among 255 other crops *from that same city* about half the time, more than 120× better than chance. Phoenix is easiest: its large-scale grid with distinctive superblocks and cul-de-sac pockets gives every place a strong signature. Bologna is hardest: much of its historic core is a dense, irregular fabric where neighbouring places genuinely look alike.

The gap between training (85.7%) and validation (47.9%) is mostly because the two tasks differ (see [Limitations](#limitations-and-caveats)), not only overfitting. Validation accuracy was still rising slowly when training ended and never turned down.

---

## Using the eye-test app

The app has eight views. All of them follow the same selected place, so you can switch views without losing it.

| View | What it shows |
|---|---|
| ❓ **Guide** | How to use the app. |
| 🔍 **Neighbours** | The query crop and its *k* most similar places, with cosine scores and which cities they come from. |
| 📐 **Morphology** | Whether the neighbours are measurably more alike than a random group of the same size. "std ratio" below 1 means tighter than random. |
| 🌍 **Latent map** | Every place as a dot, on PCA axes or t-SNE, coloured by city, cluster or any measurement. |
| 🧬 **Clusters** | The street types k-means finds: a description of each, how much they mix cities, fingerprints and example crops. |
| 🗺️ **City map** | A city's street map coloured by cluster. Click anywhere to see that spot and its look-alikes elsewhere. Includes small multiples to compare cities side by side. |
| 📖 **Interpret** | What each PCA axis correlates with, the crops at both ends of an axis, and per-city averages. |
| ⚖️ **Compare** | Pick a spot in two cities and get their similarity score and measurements side by side. |

![City map view of Phoenix coloured by cluster](docs/app_citymap.png)

*City map view: Phoenix's street network coloured by cluster, with the selected spot (red ×) and its look-alikes from other cities. Click anywhere on the map to explore.*

**Sidebar settings:**
- **neighbours**: how many look-alikes to show.
- **cross-city only** (on by default): hide matches from the query's own city. This is the real test of the model, because grid points in the same city are only 750 m apart and their 1 km crops overlap, so same-city matches are partly trivial.
- **min cosine**: hide weak matches.
- **k-means clusters**: the number of street types.

---

## Reproducing everything

**1. Get the street graphs.** Download each city with OSMnx 2.1.1 (`network_type="drive"`) and save each graph as `training/cities/<city>.pkl`. The graphs aren't in the repo because of their size (~400 MB).

**2. Train.**
```bash
cd training
pip install -r requirements.txt
jupyter notebook Train.ipynb
```
Checkpoints are written to `training/runs/`. Copy the `_best.pt` file to `eyetest/model/`.

**3. Embed the grid.**
```bash
cd eyetest
python embed_grid.py --graphs ../training/cities --ckpt model/cities_57_deep_best.pt
```
This writes `data/geom_<city>.npz` and `data/embeddings.npz`. Options: `--spacing` (grid spacing, default 750 m), `--min-road` (default 3000 m) and `--reuse-geom` (skip cities whose geometry already exists).

**4. Draw the city maps.**
```bash
python make_citymaps.py
```

**5. Run the app.** `streamlit run app.py`. On first use of the measurement views, it computes `data/morph.npz` and caches it.

---

## Limitations and caveats

- **Overlapping positive pairs.** The two crops in a training pair share 51–87% of their area. Part of the validation accuracy therefore measures *re-identifying a place* (matching shared streets) rather than purely *recognising a pattern*. Rotation and mirroring make this harder, but don't remove it. The eye-test app exists to check the morphology claim directly, and stronger tests are listed below.
- **Different negatives in training and validation.** Training batches mix cities, so the model can partly separate pairs by recognising a city's overall style. Validation batches come from one city. This makes the two accuracies not directly comparable and explains much of the gap between them.
- **No separate test set.** The best checkpoint is chosen using the same three cities whose scores are reported. The effect is small here (best 47.9% vs final 47.6%), but a fourth, untouched set of cities would give an unbiased number.
- **Drivable streets only.** Footpaths, pedestrian streets and alleys are excluded. Places whose character lives in their walking network (Venice, parts of Fez, many historic cores) are under-represented.
- **OpenStreetMap coverage varies.** Mapping is more complete in some cities than others. A sparsely mapped area can look like a sparse street pattern.
- **Square extents around a centre.** Each city is a square window around its centre, not its administrative or built-up area, so some cities include more suburb than others.
- **Coordinate precision.** Geometry is stored as 32-bit floats in UTM metres. At large coordinates (e.g. southern-hemisphere northings around 6,000,000 m) this rounds positions to about 0.5 m. That's far below the 8.9 m pixel size, but close to the 1 m rounding used to detect intersections.

**Ideas for stronger evaluation:** train a linear model from fingerprints to the six morphology measurements and score it on held-out cities; report the Morphology-view test averaged over all places instead of one at a time; and try positive pairs that don't overlap at all (offsets above 1 km).

---

## Data and licence

**Street data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors.**

Everything in `eyetest/data/` (`geom_<city>.npz`, `citymaps/`, `embeddings.npz` and `morph.npz`) is derived from OpenStreetMap and is made available under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/).

The code is licensed under the [MIT License](LICENSE).

## References

- Chen, T., Kornblith, S., Norouzi, M. and Hinton, G. (2020). *A Simple Framework for Contrastive Learning of Visual Representations* (SimCLR). [arXiv:2002.05709](https://arxiv.org/abs/2002.05709)
- Oord, A. van den, Li, Y. and Vinyals, O. (2018). *Representation Learning with Contrastive Predictive Coding* (InfoNCE). [arXiv:1807.03748](https://arxiv.org/abs/1807.03748)
- He, K., Zhang, X., Ren, S. and Sun, J. (2016). *Deep Residual Learning for Image Recognition* (ResNet). [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Boeing, G. (2017). *OSMnx: New methods for acquiring, constructing, analyzing, and visualizing complex street networks.* Computers, Environment and Urban Systems 65.
- Boeing, G. (2019). *Urban spatial order: street network orientation, configuration, and entropy.* Applied Network Science 4.
- Bridson, R. (2007). *Fast Poisson disk sampling in arbitrary dimensions.* SIGGRAPH sketches.
