import scipy.io as scio
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path


def visualize_mat_image(mat_file_path, var_name='sr', save_img=False):
    """
    Load and visualize an image from a .mat file
    
    Args:
        mat_file_path: Path to the .mat file
        var_name: Name of the variable containing the image (default: 'sr')
        save_img: Whether to save the visualization as an image file
    """
    # Load the .mat file
    data = scio.loadmat(mat_file_path)
    
    # Check if the variable exists in the file
    if var_name not in data:
        print(f"Variable '{var_name}' not found in {mat_file_path}")
        print(f"Available variables: {list(data.keys())}")
        return
    
    # Get the image data
    image_data = data[var_name]
    
    print(f"File: {mat_file_path}")
    print(f"Image shape: {image_data.shape}")
    print(f"Image data type: {image_data.dtype}")
    print(f"Value range: [{np.min(image_data):.3f}, {np.max(image_data):.3f}]")
    
    # Display the image
    plt.figure(figsize=(10, 8))
    
    # Determine how to display based on dimensions
    if len(image_data.shape) == 2:  # Grayscale image
        plt.imshow(image_data, cmap='gray')
        plt.colorbar()
    elif len(image_data.shape) == 3:  # Color image
        # Ensure values are in proper range for display
        if image_data.max() > 1.0 or image_data.min() < 0.0:
            # Normalize to [0, 1] range if needed
            image_norm = (image_data - image_data.min()) / (image_data.max() - image_data.min())
        else:
            image_norm = image_data
        plt.imshow(image_norm)
        plt.colorbar()
    else:
        print(f"Unsupported image format with shape: {image_data.shape}")
        return
    
    plt.title(f'{var_name} - Shape: {image_data.shape}')
    plt.axis('off')  # Turn off axis
    
    if save_img:
        # Save as png file
        output_path = Path(mat_file_path).with_suffix('.png')
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0.1)
        print(f"Saved visualization as: {output_path}")
    
    plt.show()


def batch_visualize_mat_images(folder_path, var_name='sr', max_count=10):
    """
    Visualize multiple .mat files in a folder
    
    Args:
        folder_path: Path to folder containing .mat files
        var_name: Name of the variable containing the image (default: 'sr')
        max_count: Maximum number of files to visualize
    """
    folder_path = Path(folder_path)
    mat_files = list(folder_path.glob("output_mulExm_*.mat"))
    
    if not mat_files:
        print(f"No .mat files found in {folder_path}")
        return
    
    print(f"Found {len(mat_files)} .mat files")
    
    # Limit the number of files to visualize
    mat_files = mat_files[:min(max_count, len(mat_files))]
    
    for i, mat_file in enumerate(mat_files):
        print(f"\n--- Visualizing {i+1}/{len(mat_files)}: {mat_file.name} ---")
        
        # Create subplot if visualizing multiple images
        if len(mat_files) > 1:
            plt.subplot(2, min(5, len(mat_files)), i+1)
            
            data = scio.loadmat(mat_file)
            if var_name in data:
                image_data = data[var_name]
                
                if len(image_data.shape) == 2:  # Grayscale
                    plt.imshow(image_data, cmap='gray')
                elif len(image_data.shape) == 3:  # RGB
                    if image_data.max() > 1.0 or image_data.min() < 0.0:
                        image_norm = (image_data - image_data.min()) / (image_data.max() - image_data.min())
                    else:
                        image_norm = image_data
                    plt.imshow(image_norm)
                
                plt.title(f'{mat_file.stem}\n{image_data.shape}', fontsize=8)
                plt.axis('off')
            else:
                print(f"Variable '{var_name}' not found in {mat_file}")
        else:
            # Single image visualization
            visualize_mat_image(mat_file, var_name)
    
    if len(mat_files) > 1:
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # Example usage
    import sys
    if len(sys.argv) > 1:
        mat_file_path = sys.argv[1]
        visualize_mat_image(mat_file_path)
    else:
        print("Usage: python PNGfile.py <path_to_mat_file>")
        print("Or specify a folder to visualize all .mat files in it")