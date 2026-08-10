# 🩺 Detecting Diabetic Retinopathy Using Deep Learning

A deep learning-based project for detecting and classifying **diabetic retinopathy from retinal fundus images**. The project explores convolutional neural network architectures and evaluates their ability to identify different severity levels of diabetic retinopathy.

## 📌 Project Overview

Diabetic retinopathy is a diabetes-related eye disease that can lead to vision loss and blindness if it is not detected and treated at an early stage.

The objective of this project is to use **deep learning and retinal image analysis** to automatically identify diabetic retinopathy severity levels. The approach can help reduce the dependency on completely manual image screening and support faster analysis of retinal images.

The project uses retinal fundus images and investigates multiple deep learning architectures, including:

* Convolutional Neural Network (CNN)
* ResNet-style CNN architecture
* LeNet
* DenseNet121 with transfer learning

## 🎯 Objectives

* Detect diabetic retinopathy from retinal fundus images.
* Classify retinal images according to diabetic retinopathy severity.
* Apply image preprocessing techniques to improve model performance.
* Address class imbalance using data augmentation/resampling.
* Compare different CNN-based architectures.
* Experiment with different optimizers.
* Evaluate models using classification accuracy and Quadratic Weighted Kappa.

## 🧠 Diabetic Retinopathy Classification

The project performs classification across **five diabetic retinopathy severity classes**. The CNN models use a final softmax layer with five output classes.

The project also experiments with a multilabel representation where a higher severity level includes the preceding severity levels.

## 🔄 Project Workflow

```text
Retinal Fundus Images
        ↓
Image Preprocessing
        ↓
Image Resizing / Transformation
        ↓
Dataset Analysis
        ↓
Train / Validation Split
        ↓
Class Imbalance Analysis
        ↓
Data Augmentation / Resampling
        ↓
Deep Learning Models
        ↓
CNN / ResNet / LeNet / DenseNet121
        ↓
Model Training
        ↓
Prediction
        ↓
Performance Evaluation
        ↓
Diabetic Retinopathy Classification
```

## 🗂️ Dataset

The project works with retinal fundus images used for diabetic retinopathy classification.

The notebook performs a **stratified train-validation split**, with 15% of the data used for validation. The resulting shapes shown in the notebook are:

| Dataset    | Samples |
| ---------- | ------: |
| Training   |  29,857 |
| Validation |   5,269 |

The notebook also identifies significant class imbalance, with the dataset biased toward class 0. Data augmentation/resampling is therefore used to improve class balance.

> **Note:** The original dataset should be obtained from its respective source rather than committed directly to this repository.

## ⚙️ Data Preprocessing

The project includes preprocessing of retinal images before training the deep learning models.

The preprocessing pipeline includes:

* Loading retinal images
* Image resizing
* Preparing image arrays
* Splitting the dataset into training and validation sets
* Stratified sampling
* Class distribution analysis
* Data augmentation/resampling
* Preparing grayscale and RGB inputs depending on the model architecture

The CNN-based models use an image size of **224 × 224**. DenseNet121 is configured with a **224 × 224 × 3 RGB input**.

## 🧪 Models Implemented

### 1. Convolutional Neural Network

The custom CNN contains multiple convolution and max-pooling layers followed by fully connected layers.

Key components include:

* Conv2D layers
* MaxPooling2D layers
* Flatten layer
* Dropout layers
* Dense layer
* Softmax output layer

The CNN uses five output classes for diabetic retinopathy severity classification.

### 2. Optimizer Comparison

The CNN implementation experiments with multiple optimizers:

* Adadelta
* Adagrad
* Adam
* RMSprop
* SGD

Training history is plotted for the different optimizers to compare accuracy and loss behavior.

### 3. ResNet-Style Architecture

A deeper convolutional architecture is also implemented with progressively increasing convolutional filters.

The model is trained using:

* Adam optimizer
* Sparse categorical cross-entropy loss
* Accuracy metric
* 10 training epochs

### 4. LeNet

A LeNet-based architecture is implemented for comparison.

The architecture contains:

* Convolutional layers
* Max-pooling layers
* Fully connected layers
* Five-class softmax output

### 5. DenseNet121

The project also uses **DenseNet121** with ImageNet pretrained weights.

The DenseNet base is frozen and additional classification layers are added:

```text
DenseNet121
    ↓
Flatten
    ↓
Dense(256, ReLU)
    ↓
Dropout(0.5)
    ↓
Dense(128, ReLU)
    ↓
Dense(5, Softmax)
```

The DenseNet model is trained for 15 epochs using the Adam optimizer.

## 📊 Model Evaluation

The project evaluates model performance using:

### Accuracy

Accuracy is used as a standard classification metric during model compilation and evaluation.

### Quadratic Weighted Kappa

Because diabetic retinopathy severity levels are ordinal, the project also calculates **Quadratic Weighted Kappa (QWK)**.

```python
cohen_kappa_score(
    y_true,
    y_pred,
    weights='quadratic'
)
```

The notebook calculates QWK after obtaining the predicted class using the class with the highest predicted probability.

## 💾 Model Saving

The trained model can be saved using Keras:

```python
model.save("diabetic_retinopathy_model.keras")
```

The notebook also demonstrates loading a saved model and performing inference on test features.

## 🛠️ Technologies Used

| Technology   | Purpose                          |
| ------------ | -------------------------------- |
| Python       | Programming language             |
| TensorFlow   | Deep learning framework          |
| Keras        | Neural network development       |
| NumPy        | Numerical computation            |
| OpenCV       | Image processing                 |
| Matplotlib   | Visualization                    |
| Scikit-learn | Dataset splitting and evaluation |
| CNN          | Image classification             |
| ResNet       | Deep CNN experimentation         |
| LeNet        | CNN comparison                   |
| DenseNet121  | Transfer learning                |

## 📁 Project Structure

```text
Detecting-Diabetic-Retinopathy/
│
├── Diabetic_Retinopathy_Minor_Project_.ipynb
├── diabetic_retinopathy_model.keras
├── README.md
│
├── dataset/
│   ├── train/
│   └── validation/
│
├── models/
│   ├── cnn/
│   ├── resnet/
│   ├── lenet/
│   └── densenet/
│
└── results/
    ├── training_plots/
    └── evaluation/
```

> The exact repository structure should be updated according to the files that are actually pushed to GitHub.

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2. Install the required libraries

```bash
pip install numpy pandas matplotlib opencv-python scikit-learn tensorflow
```

### 3. Open the notebook

The main implementation is available in:

```text
Diabetic_Retinopathy_Minor_Project_.ipynb
```

You can run it using Jupyter Notebook, JupyterLab, or Google Colab.

### 4. Prepare the dataset

Download and prepare the retinal image dataset according to the paths used in the notebook.

### 5. Train the model

Run the notebook cells sequentially to:

1. Load the dataset
2. Preprocess images
3. Split the dataset
4. Analyze class distribution
5. Perform augmentation/resampling
6. Train the models
7. Evaluate predictions
8. Save the trained model

## 📈 Results

The project compares multiple deep learning architectures and optimizer configurations.

The evaluation includes:

* Training accuracy
* Validation accuracy
* Training loss
* Validation loss
* Quadratic Weighted Kappa

### Results Placeholder

> Add the final accuracy and QWK values here after selecting the final/best model from your experiments.

| Model       | Accuracy | Quadratic Weighted Kappa |
| ----------- | -------: | -----------------------: |
| CNN         |        — |                        — |
| ResNet      |        — |                        — |
| LeNet       |        — |                        — |
| DenseNet121 |        — |                        — |

## 🖼️ Project Screenshots

### Retinal Image Samples

Add your retinal image samples here:

```markdown
![Retinal Image Samples](images/retinal_samples.png)
```

### Class Distribution

```markdown
![Class Distribution](images/class_distribution.png)
```

### Training Performance

```markdown
![Training Performance](images/training_performance.png)
```

### Model Architecture

```markdown
![Model Architecture](images/model_architecture.png)
```

## 👥 Team Members

* **Ch. Manohari**
* **C. Jaya Saraswathi**
* **K. Naga Sai Surya Gopal**

## 🔮 Future Enhancements

* Improve classification performance using advanced transfer-learning techniques.
* Experiment with additional pretrained architectures.
* Improve image preprocessing and augmentation.
* Develop a user-friendly interface for uploading retinal images.
* Provide prediction confidence along with the predicted severity.
* Deploy the trained model as a web-based application.
* Explore explainable AI techniques to highlight important retinal regions.

## ⚠️ Disclaimer

This project is developed for **academic and research purposes**. The predictions generated by the model should not be considered a substitute for professional ophthalmological diagnosis or medical advice.

## ⭐ Acknowledgement

This project focuses on applying deep learning techniques to retinal fundus image analysis and automated diabetic retinopathy classification.
