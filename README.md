# Contact-Aware Point Cloud Representation Demo

This repository contains a minimal toy demo for visualizing object-centric contact representation in robotic manipulation.

The demo represents a simple 3D object as a point cloud and attaches contact-related features to each surface point, including:

- contact probability
- manipulation-region mask
- toy contact-force vector

The goal is not to reproduce a full robotic manipulation model, but to build an intuitive representation-level understanding of how contact information can be attached to object geometry.

## Motivation

In robotic manipulation, visual recognition alone is often insufficient. A robot also needs to understand where an object can be contacted, how contact may change the object state, and which interaction patterns may generalize to new objects, tasks, or robot embodiments.

This toy demo was created as an initial exercise to understand contact-aware object representations, inspired by recent research on contact-centric robotic manipulation.

## Demo Output

The figure below visualizes a toy object point cloud with a contact heatmap.

- Each point represents a surface point of the object.
- The color indicates contact probability.
- Brighter regions indicate higher-probability contact areas.
- The marked center represents the intended contact region.

![Toy Contact Heatmap](manifoundation_contact_demo/outputs/toy_contact_heatmap.png)

## Representation

For each object point, the demo stores:

```python
point_i = (x_i, y_i, z_i)
contact_probability_i = h_i
manipulation_mask_i = m_i
force_vector_i = f_i
