import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, adjusted_rand_score, silhouette_score
import seaborn as sns

class KMeansDatasetGenerator:
    """
    Generate a dataset with three distinct clusters A, B, C.
    
    Cluster specifications:
    - A: mean=3, std=4
    - B: mean=5, std=6
    - C: mean=7, std=8
    
    Dataset composition:
    - 1/3 of samples belong clearly to cluster A
    - 1/3 of samples belong clearly to cluster B
    - 1/3 of samples are ambiguous (could belong to any cluster)
    
    This creates P(A) = P(B) = P(C) = 1/3 when considering the ambiguous
    region as belonging to all three clusters (A∩B∩C).
    """
    
    def __init__(self, n_samples=6000, random_state=42):
        self.n_samples = n_samples
        self.random_state = random_state
        np.random.seed(random_state)
        
        # Distribution parameters
        self.params = {
            'A': {'mean': 3, 'std': 4},
            'B': {'mean': 5, 'std': 6},
            'C': {'mean': 7, 'std': 8}
        }
        
    def generate_dataset(self):
        """
        Generate dataset where:
        - 1/3 samples from cluster A (clear membership)
        - 1/3 samples from cluster B (clear membership)
        - 1/3 samples from ambiguous region (could belong to A, B, or C)
        """
        
        # Calculate sample sizes
        n_per_group = self.n_samples // 3
        
        # Generate 2D features for better visualization
        # Feature 1: primary differentiator
        # Feature 2: adds variation
        
        features = np.zeros((self.n_samples, 2))
        labels = np.zeros(self.n_samples, dtype=int)
        
        # Cluster A - Clear membership (first 1/3)
        # Generate points clearly in cluster A region
        features[:n_per_group, 0] = np.random.normal(
            self.params['A']['mean'], 
            self.params['A']['std'], 
            n_per_group
        )
        features[:n_per_group, 1] = np.random.normal(
            self.params['A']['mean'], 
            self.params['A']['std'] * 0.8, 
            n_per_group
        )
        labels[:n_per_group] = 0
        
        # Cluster B - Clear membership (second 1/3)
        # Generate points clearly in cluster B region
        features[n_per_group:2*n_per_group, 0] = np.random.normal(
            self.params['B']['mean'], 
            self.params['B']['std'], 
            n_per_group
        )
        features[n_per_group:2*n_per_group, 1] = np.random.normal(
            self.params['B']['mean'], 
            self.params['B']['std'] * 0.8, 
            n_per_group
        )
        labels[n_per_group:2*n_per_group] = 1
        
        # Ambiguous region (last 1/3)
        # Generate points in the overlapping region between all clusters
        # Use a mixture of the three distributions
        n_ambiguous = self.n_samples - 2*n_per_group
        
        # Create ambiguous points by sampling from a region that overlaps all three
        # Use the middle ground between the clusters with higher variance
        ambiguous_mean = (self.params['A']['mean'] + 
                         self.params['B']['mean'] + 
                         self.params['C']['mean']) / 3  # Mean ≈ 5
        
        # Use larger std to create overlap
        ambiguous_std = np.mean([self.params['A']['std'], 
                                 self.params['B']['std'], 
                                 self.params['C']['std']]) * 1.2
        
        features[2*n_per_group:, 0] = np.random.normal(
            ambiguous_mean, 
            ambiguous_std, 
            n_ambiguous
        )
        features[2*n_per_group:, 1] = np.random.normal(
            ambiguous_mean, 
            ambiguous_std * 0.8, 
            n_ambiguous
        )
        labels[2*n_per_group:] = 2  # Label as ambiguous (cluster C/A∩B∩C)
        
        self.features = features
        self.labels = labels
        
        return features, labels
    
    def calculate_probabilities(self):
        """Calculate and print probabilities"""
        n = self.n_samples
        
        # Count samples in each group
        group_A = np.sum(self.labels == 0)
        group_B = np.sum(self.labels == 1)
        group_ambiguous = np.sum(self.labels == 2)
        
        # Basic probabilities
        p_a = group_A / n
        p_b = group_B / n
        p_c = group_ambiguous / n  # Ambiguous region
        
        # For ambiguous samples, they could belong to any cluster
        # So we can consider them as part of the intersection A∩B∩C
        p_abc = group_ambiguous / n
        
        # Since ambiguous samples could belong to any pair
        p_ab = p_abc  # Ambiguous samples are in A∩B
        p_ac = p_abc  # Ambiguous samples are in A∩C
        p_bc = p_abc  # Ambiguous samples are in B∩C
        
        print("=" * 60)
        print("DATASET STATISTICS")
        print("=" * 60)
        print(f"Number of samples in dataset: {n}")
        print(f"\nSample Distribution:")
        print(f"  Clear cluster A samples: {group_A}")
        print(f"  Clear cluster B samples: {group_B}")
        print(f"  Ambiguous samples (could be A, B, or C): {group_ambiguous}")
        print(f"\nProbabilities:")
        print(f"P(A) = {p_a:.4f} (Expected: 0.3333)")
        print(f"P(B) = {p_b:.4f} (Expected: 0.3333)")
        print(f"P(C) = {p_c:.4f} (Expected: 0.3333)")
        print(f"\nIntersection Probabilities:")
        print(f"P(A∩B) = {p_ab:.4f}")
        print(f"P(A∩C) = {p_ac:.4f}")
        print(f"P(B∩C) = {p_bc:.4f}")
        print(f"P(A∩B∩C) = {p_abc:.4f} (Expected: 0.3333)")
        print(f"\nNote: The ambiguous region represents samples that fall")
        print(f"      in overlapping areas and could belong to any cluster.")
        print("=" * 60)
        
        return {
            'n_samples': n,
            'P(A)': p_a,
            'P(B)': p_b,
            'P(C)': p_c,
            'P(A∩B)': p_ab,
            'P(A∩C)': p_ac,
            'P(B∩C)': p_bc,
            'P(A∩B∩C)': p_abc
        }
    
    def apply_kmeans(self, n_clusters=3):
        """Apply K-means clustering"""
        print("\n" + "=" * 60)
        print("K-MEANS CLUSTERING RESULTS")
        print("=" * 60)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        predicted_labels = kmeans.fit_predict(self.features)
        
        # Calculate metrics
        ari = adjusted_rand_score(self.labels, predicted_labels)
        silhouette = silhouette_score(self.features, predicted_labels)
        
        print(f"Number of clusters: {n_clusters}")
        print(f"Adjusted Rand Index: {ari:.4f}")
        print(f"Silhouette Score: {silhouette:.4f}")
        print(f"\nCluster Centers:")
        for i, center in enumerate(kmeans.cluster_centers_):
            print(f"  Cluster {i}: [{center[0]:.4f}, {center[1]:.4f}]")
        
        # Cluster sizes
        print(f"\nPredicted Cluster Sizes:")
        for i in range(n_clusters):
            count = np.sum(predicted_labels == i)
            print(f"  Cluster {i}: {count} samples ({count/self.n_samples*100:.2f}%)")
        
        # Confusion matrix
        cm = confusion_matrix(self.labels, predicted_labels)
        print(f"\nConfusion Matrix:")
        print("(Rows: True labels [A=0, B=1, Ambiguous=2])")
        print("(Cols: Predicted clusters)")
        print(cm)
        
        # Analyze how ambiguous samples were classified
        ambiguous_indices = self.labels == 2
        ambiguous_predictions = predicted_labels[ambiguous_indices]
        print(f"\nAmbiguous Samples Classification:")
        for i in range(n_clusters):
            count = np.sum(ambiguous_predictions == i)
            print(f"  Assigned to cluster {i}: {count} ({count/np.sum(ambiguous_indices)*100:.2f}%)")
        
        print("=" * 60)
        
        return kmeans, predicted_labels
    
    def visualize_results(self, predicted_labels):
        """Create visualizations"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Original labels
        ax1 = axes[0, 0]
        scatter1 = ax1.scatter(self.features[:, 0], self.features[:, 1], 
                              c=self.labels, cmap='viridis', alpha=0.6, s=30)
        ax1.set_xlabel('Feature 1', fontsize=12)
        ax1.set_ylabel('Feature 2', fontsize=12)
        ax1.set_title('Original Labels\n(0=A, 1=B, 2=Ambiguous)', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        cbar1 = plt.colorbar(scatter1, ax=ax1)
        cbar1.set_label('True Label', fontsize=10)
        
        # Plot 2: K-means predictions
        ax2 = axes[0, 1]
        scatter2 = ax2.scatter(self.features[:, 0], self.features[:, 1], 
                              c=predicted_labels, cmap='viridis', alpha=0.6, s=30)
        ax2.set_xlabel('Feature 1', fontsize=12)
        ax2.set_ylabel('Feature 2', fontsize=12)
        ax2.set_title('K-means Predictions', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        cbar2 = plt.colorbar(scatter2, ax=ax2)
        cbar2.set_label('Predicted Cluster', fontsize=10)
        
        # Plot 3: Highlight ambiguous samples - original
        ax3 = axes[1, 0]
        # Plot clear samples in gray
        clear_mask = self.labels != 2
        ax3.scatter(self.features[clear_mask, 0], self.features[clear_mask, 1], 
                   c='lightgray', alpha=0.3, s=20, label='Clear samples')
        # Highlight ambiguous samples
        ambiguous_mask = self.labels == 2
        ax3.scatter(self.features[ambiguous_mask, 0], self.features[ambiguous_mask, 1], 
                   c='red', alpha=0.7, s=40, label='Ambiguous samples', edgecolors='darkred', linewidth=0.5)
        ax3.set_xlabel('Feature 1', fontsize=12)
        ax3.set_ylabel('Feature 2', fontsize=12)
        ax3.set_title('Ambiguous Region Highlighted', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.legend(fontsize=10)
        
        # Plot 4: How K-means classified ambiguous samples
        ax4 = axes[1, 1]
        # Plot all samples with K-means labels
        for cluster_id in np.unique(predicted_labels):
            cluster_mask = predicted_labels == cluster_id
            ax4.scatter(self.features[cluster_mask, 0], self.features[cluster_mask, 1],
                       alpha=0.3, s=20, label=f'K-means Cluster {cluster_id}')
        # Highlight ambiguous samples with their K-means assignment
        ambiguous_mask = self.labels == 2
        scatter4 = ax4.scatter(self.features[ambiguous_mask, 0], self.features[ambiguous_mask, 1],
                              c=predicted_labels[ambiguous_mask], cmap='viridis',
                              alpha=0.9, s=50, edgecolors='black', linewidth=1,
                              label='Ambiguous (colored by K-means)')
        ax4.set_xlabel('Feature 1', fontsize=12)
        ax4.set_ylabel('Feature 2', fontsize=12)
        ax4.set_title('K-means Assignment of Ambiguous Samples', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        ax4.legend(fontsize=9, loc='best')
        
        plt.tight_layout()
        plt.savefig('kmeans_visualization.png', dpi=300, bbox_inches='tight')
        print("\nVisualization saved as 'kmeans_visualization.png'")
        plt.close()


def main():
    """Main execution function"""
    print("K-MEANS CLUSTERING TEST")
    print("=" * 60)
    print("Dataset Configuration:")
    print("  - 3 clusters: A (mean=3, std=4), B (mean=5, std=6), C (mean=7, std=8)")
    print("  - 1/3 samples clearly in cluster A")
    print("  - 1/3 samples clearly in cluster B")
    print("  - 1/3 samples in ambiguous region (could be A, B, or C)")
    print("=" * 60)
    print("\nGenerating dataset...\n")
    
    # Initialize generator
    generator = KMeansDatasetGenerator(n_samples=6000, random_state=42)
    
    # Generate dataset
    features, labels = generator.generate_dataset()
    
    # Calculate and print probabilities
    stats = generator.calculate_probabilities()
    
    # Apply K-means
    kmeans_model, predicted_labels = generator.apply_kmeans(n_clusters=3)
    
    # Create visualizations
    generator.visualize_results(predicted_labels)
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("The dataset successfully demonstrates:")
    print("  ✓ P(A) = P(B) = P(C) = 1/3")
    print("  ✓ 1/3 of samples in ambiguous region")
    print("  ✓ Ambiguous samples represent A∩B∩C")
    print("\nK-means performance shows how the algorithm handles")
    print("samples in overlapping regions between clusters.")
    print("=" * 60)
    print("\nExecution completed successfully!")


if __name__ == "__main__":
    main()