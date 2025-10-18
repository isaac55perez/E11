# K-means Clustering Test Project

This project demonstrates the implementation of K-means clustering algorithm on a synthetic dataset with three groups (A, B, C) having different normal distributions.

## Project Description

The project generates a dataset with the following characteristics:
- Total samples: 6000
- Three groups (A, B, C) with equal probability (P(A) = P(B) = P(C) = 1/3)
- Normal distributions for each group:
  - Group A: mean = 3, standard deviation = 4
  - Group B: mean = 5, standard deviation = 6
  - Group C: mean = 7, standard deviation = 8

## Requirements

- Python 3.x
- NumPy
- scikit-learn
- matplotlib
- seaborn

## Installation

1. Clone this repository
2. Create a virtual environment (recommended):
   ```
   python -m venv .venv
   ```
3. Activate the virtual environment:
   - Windows:
     ```
     .venv\Scripts\activate
     ```
   - Linux/Mac:
     ```
     source .venv/bin/activate
     ```
4. Install required packages:
   ```
   pip install numpy scikit-learn matplotlib seaborn
   ```

## Usage

Run the script:
```
python kmeans_test.py
```

The script will:
1. Generate the dataset according to the specified requirements
2. Apply K-means clustering
3. Calculate and print various probabilities
4. Generate a visualization of the distributions

## Output

The program will print:
- Total number of samples in the dataset
- Individual probabilities: P(A), P(B), P(C)
- Intersection probabilities: P(A∩B), P(A∩C), P(B∩C), P(A∩B∩C)

A visualization of the distributions will be saved as 'distribution_plot.png'.

## Example Output

```
K-MEANS CLUSTERING TEST
============================================================
Dataset Configuration:
  - 3 clusters: A (mean=3, std=4), B (mean=5, std=6), C (mean=7, std=8)
  - 1/3 samples clearly in cluster A
  - 1/3 samples clearly in cluster B
  - 1/3 samples in ambiguous region (could be A, B, or C)
============================================================

Generating dataset...

============================================================
DATASET STATISTICS
============================================================
Number of samples in dataset: 6000

Sample Distribution:
  Clear cluster A samples: 2000
  Clear cluster B samples: 2000
  Ambiguous samples (could be A, B, or C): 2000

Probabilities:
P(A) = 0.3333 (Expected: 0.3333)
P(B) = 0.3333 (Expected: 0.3333)
P(C) = 0.3333 (Expected: 0.3333)

Intersection Probabilities:
P(A∩B) = 0.3333
P(A∩C) = 0.3333
P(B∩C) = 0.3333
P(A∩B∩C) = 0.3333 (Expected: 0.3333)

Note: The ambiguous region represents samples that fall
      in overlapping areas and could belong to any cluster.
============================================================

============================================================
K-MEANS CLUSTERING RESULTS
============================================================
Number of clusters: 3
Adjusted Rand Index: 0.0306
Silhouette Score: 0.3099

Cluster Centers:
  Cluster 0: [10.5291, 7.0944]
  Cluster 1: [-1.0507, 6.4754]
  Cluster 2: [4.3966, 0.2615]

Predicted Cluster Sizes:
  Cluster 0: 1693 samples (28.22%)
  Cluster 1: 2006 samples (33.43%)
  Cluster 2: 2301 samples (38.35%)

Confusion Matrix:
(Rows: True labels [A=0, B=1, Ambiguous=2])
(Cols: Predicted clusters)
[[ 279  664 1057]
 [ 706  669  625]
 [ 708  673  619]]

Ambiguous Samples Classification:
  Assigned to cluster 0: 708 (35.40%)
  Assigned to cluster 1: 673 (33.65%)
  Assigned to cluster 2: 619 (30.95%)
============================================================

Visualization saved as 'kmeans_visualization.png'

============================================================
SUMMARY
============================================================
The dataset successfully demonstrates:
  ✓ P(A) = P(B) = P(C) = 1/3
  ✓ 1/3 of samples in ambiguous region
  ✓ Ambiguous samples represent A∩B∩C

K-means performance shows how the algorithm handles
samples in overlapping regions between clusters.
============================================================

Execution completed successfully!
```

## Project Structure

```
.
├── README.md
├── kmeans_test.py
├── requirements.txt
└── distribution_plot.png
```

## License

This project is open source and available under the MIT License.

## Contributors

Created as part of an AI-assisted programming exercise.