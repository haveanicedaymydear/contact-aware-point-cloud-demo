import os
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d


def create_cuboid_surface_point_cloud(n_points: int = 6000) -> np.ndarray:
    """
    Create a toy cuboid surface point cloud.
    This represents an object surface in 3D space.
    """
    np.random.seed(42)

    # Cuboid size
    lx, ly, lz = 2.0, 1.0, 0.6

    points = []

    # We sample points from six surfaces of a cuboid.
    faces = np.random.choice(6, size=n_points)

    for face in faces:
        x = np.random.uniform(-lx / 2, lx / 2)
        y = np.random.uniform(-ly / 2, ly / 2)
        z = np.random.uniform(-lz / 2, lz / 2)

        if face == 0:
            x = lx / 2
        elif face == 1:
            x = -lx / 2
        elif face == 2:
            y = ly / 2
        elif face == 3:
            y = -ly / 2
        elif face == 4:
            z = lz / 2
        elif face == 5:
            z = -lz / 2

        points.append([x, y, z])

    return np.array(points, dtype=np.float32)


def compute_contact_representation(points: np.ndarray):
    """
    Attach contact-related features to each object point:
    1. contact heatmap value
    2. manipulation-region mask
    3. toy contact force vector
    """

    # Imagine the robot should contact the right-front-upper region.
    contact_center = np.array([0.85, 0.35, 0.22], dtype=np.float32)

    # Distance from each object point to the intended contact region.
    distances = np.linalg.norm(points - contact_center, axis=1)

    # Convert distance into contact probability.
    # Nearby points receive higher contact scores.
    sigma = 0.22
    contact_heatmap = np.exp(-(distances ** 2) / (2 * sigma ** 2))

    # Define manipulation region mask.
    manipulation_mask = (contact_heatmap > 0.35).astype(np.float32)

    # Define a toy force direction:
    # inward + upward, representing a possible push/lift contact.
    force_direction = np.array([-0.35, -0.15, 1.0], dtype=np.float32)
    force_direction = force_direction / np.linalg.norm(force_direction)

    # Each point's force vector is scaled by its contact probability.
    force_vectors = contact_heatmap[:, None] * force_direction[None, :]

    return contact_heatmap, manipulation_mask, force_vectors, contact_center


def save_open3d_point_cloud(points: np.ndarray, contact_heatmap: np.ndarray, output_path: str):
    """
    Save colored point cloud as .ply.
    Color represents contact probability.
    """

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # Use matplotlib colormap to convert contact heatmap into RGB colors.
    colors = plt.cm.jet(contact_heatmap)[:, :3]
    pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.io.write_point_cloud(output_path, pcd)
    return pcd


def save_static_figure(
    points: np.ndarray,
    contact_heatmap: np.ndarray,
    contact_center: np.ndarray,
    output_path: str,
):
    """
    Save a static 3D scatter plot for Reading Note / SoP evidence.
    """

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    scatter = ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=contact_heatmap,
        s=4,
        alpha=0.85,
    )

    ax.scatter(
        contact_center[0],
        contact_center[1],
        contact_center[2],
        s=120,
        marker="x",
        label="Intended contact center",
    )

    ax.set_title("Toy Object Point Cloud with Contact Heatmap")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    cbar = plt.colorbar(scatter, ax=ax, shrink=0.65)
    cbar.set_label("Contact probability")

    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    os.makedirs("outputs", exist_ok=True)

    # 1. Create object point cloud
    points = create_cuboid_surface_point_cloud(n_points=6000)

    # 2. Compute contact representation
    contact_heatmap, manipulation_mask, force_vectors, contact_center = compute_contact_representation(points)

    # 3. Save visual outputs
    pcd_path = "outputs/toy_contact_heatmap.ply"
    figure_path = "outputs/toy_contact_heatmap.png"
    npz_path = "outputs/toy_contact_representation.npz"

    save_open3d_point_cloud(points, contact_heatmap, pcd_path)
    save_static_figure(points, contact_heatmap, contact_center, figure_path)

    # 4. Save numerical representation
    np.savez(
        npz_path,
        points=points,
        contact_heatmap=contact_heatmap,
        manipulation_mask=manipulation_mask,
        force_vectors=force_vectors,
        contact_center=contact_center,
    )

    # 5. Print summary
    print("Demo completed successfully.")
    print("Saved files:")
    print(f"- {pcd_path}")
    print(f"- {figure_path}")
    print(f"- {npz_path}")
    print()
    print("Representation shapes:")
    print("points:", points.shape)
    print("contact_heatmap:", contact_heatmap.shape)
    print("manipulation_mask:", manipulation_mask.shape)
    print("force_vectors:", force_vectors.shape)
    print()
    print("Interpretation:")
    print("Each object point has geometry coordinates, a contact probability,")
    print("a manipulation-region label, and a toy contact force vector.")


if __name__ == "__main__":
    main()