# Fashion MNIST CNN Classification

## Project Overview

This project uses deep learning to classify Fashion MNIST clothing images. A Convolutional Neural Network (CNN) model was trained to recognize 10 different clothing categories from 28x28 grayscale images.

## Dataset

The Fashion MNIST dataset contains grayscale clothing images.

Classes:

- T-shirt
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle Boot

## Technologies Used

- Python
- Pandas
- NumPy
- TensorFlow
- Keras
- Streamlit

## Model Architecture

The CNN model includes:

- Conv2D
- MaxPooling2D
- Flatten
- Dense
- Dropout
- Softmax Output Layer

## Results

The model achieved approximately **91.7% test accuracy**.

## Hugging Face Demo

https://huggingface.co/spaces/MSK34/Fashion-MNIST-CNN-Classification

## Project Structure

```text
├── README.md
├── requirements.txt
├── .streamlit/
│   └── config.toml
└── src/
    ├── streamlit_app.py
    └── fashion_mnist_cnn.h5
```

## Conclusion

The CNN model successfully classified Fashion MNIST clothing images with high accuracy. The project was deployed using Streamlit and Hugging Face Spaces.