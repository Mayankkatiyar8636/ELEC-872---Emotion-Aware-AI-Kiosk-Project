README FIRST:

1. PROJECT OVERVIEW
This notebook prepares and cleans the FER2013/FER+ facial-expression dataset, trains and evaluates CNN-based facial-expression classifiers, and includes three custom architectures:
- KioskMultiNet
- KioskRegionNet
- KioskFERNetDeep

The notebook uses eight FER+ expression categories: Neutral, Happiness, Surprise, Sadness, Anger, Disgust, Fear and Contempt.

2. REQUIRED SOFTWARE
Recommended environment:
- Python 3.10 or later
- Jupyter Notebook or Kaggle Notebooks
- A CUDA-enabled NVIDIA GPU is recommended for model training. CPU execution may be considerably slower.
- Internet access is required to download the FER+ annotation CSV and, when applicable, ImageNet pretrained weights.

3. PYTHON PACKAGE INSTALLATION
Run the following in a notebook cell or terminal to install the general Python dependencies:

    python -m pip install --upgrade pip
    python -m pip install numpy pandas matplotlib pillow scikit-learn tqdm

PyTorch and Torchvision must be installed as a compatible pair for the machine's operating system, Python version and CUDA version. Use the official PyTorch installation selector:
    https://pytorch.org/get-started/locally/

For a CPU-only environment, the official selector provides the appropriate command. For an NVIDIA GPU, select the CUDA version supported by the installed driver. Do not install an arbitrary Torchvision version independently of PyTorch.

Main libraries used in the notebook:
- torch: neural-network training, tensor operations, GPU support and model implementation.
- torchvision: image transformations and ResNet-50, EfficientNet-B0 and MobileNetV2 model architectures/weights.
- numpy: numerical and image-array operations.
- pandas: reading, combining, cleaning and exporting FER2013/FER+ data.
- Pillow (PIL): loading and converting facial images.
- matplotlib: displaying example facial images.
- scikit-learn: class-weight calculation and classification metrics.
- tqdm: training progress display.

4. DATASET AND FILE REQUIREMENTS
A. FER2013
- Attach the FER2013 dataset to the Kaggle notebook using the Add Input option.
- The notebook's KioskFERNetDeep section searches recursively under /kaggle/input for a file named fer2013.csv.
- The earlier dataset-preparation section uses the variables fer and ferplus. Ensure these are loaded from the FER2013 CSV and FER+ annotation CSV before running the first inspection and merge cells.

B. FER+ annotations
The KioskFERNetDeep section reads the official FER+ annotation file from:
    https://raw.githubusercontent.com/microsoft/FERPlus/master/fer2013new.csv

Internet access must be enabled in Kaggle for this download. The earlier dataset-preparation cells also expect a FER+ DataFrame named ferplus to have been created.

C. Kaggle paths
Some outputs and checkpoints are written to /kaggle/working/. This is a Kaggle-specific working directory. When running outside Kaggle, update those paths to a folder that exists on the local machine.

5. RECOMMENDED EXECUTION ORDER
Run the notebook from top to bottom. Complete dataset loading and cleaning before starting model training. The baseline experiments also require their experiment-running utility and output directory to be defined. See the important execution notes in Section 7 before attempting a full run.

6. NOTEBOOK CELL-BY-CELL GUIDE
The following descriptions reproduce the purpose stated by the comments at the beginning of each code cell. 

Cell 0
Inspects the FER2013 and FER+ dataset columns and sample annotation records to verify their data structure.

Cell 1
Combines FER2013 facial images with their corresponding FER+ multi-annotator annotations and verifies that the original dataset splits match.

Cell 2
Filters ambiguous and invalid annotations, then assigns each image one of eight emotion labels based on the highest annotator vote.

Cell 3
Calculates the cleaned dataset statistics, including emotion class distribution and the number of training, validation and test samples.

Cell 4
Exports the cleaned FER+ dataset and assigned emotion labels for reuse in the experiments.

Cell 5
Displays sample facial images with their assigned emotion labels to visually verify the dataset.

Cell 6
Imports the required libraries and configures the environment for data processing, model training and evaluation.

Cell 7
Defines image preprocessing and augmentation operations, including resizing, normalization, horizontal flipping and random rotation.

Cell 8
Defines a custom PyTorch Dataset class to load facial images, retrieve their emotion labels and apply the required transformations.

Cell 9
Separates the cleaned dataset into training, validation and test sets using the original FER2013 dataset partitions.

Cell 10
Displays a preprocessed facial image to verify the image transformation pipeline.

Cell 11
Calculates class weights from the training distribution to help address the imbalance between emotion categories.

Cell 12
Creates PyTorch DataLoaders to organize training, validation and test samples into batches.

Cell 13
Initializes ResNet-50 with randomly initialized weights and replaces its final classification layer with an eight-class output layer. The cell calls the run_experiment utility for the scratch-training experiment.

Cell 14
Reads the ResNet-50 scratch experiment history and reports the epoch with the highest validation Macro-F1, together with its training and validation metrics.

Cell 15
Initializes EfficientNet-B0 with randomly initialized weights and adapts its classification layer for eight emotion categories. The cell calls the run_experiment utility for the scratch-training experiment.

Cell 16
Trains MobileNetV2 from scratch and evaluates its validation accuracy and Macro-F1 score.

Cell 17
Loads ImageNet-pretrained ResNet-50 weights and replaces the original classification layer with an eight-class output layer. The cell calls the run_experiment utility for fine-tuning.

Cell 18
Reads the pretrained ResNet-50 experiment history and displays the metrics from the epoch with the highest validation Macro-F1. (Inferred from the code; no leading explanatory comment is present.)

Cell 19
Loads ImageNet-pretrained EfficientNet-B0 weights and adapts its classification layer for eight emotion categories. The cell calls the run_experiment utility for fine-tuning.

Cell 20
Reads the pretrained EfficientNet-B0 experiment history and displays the metrics from the epoch with the highest validation Macro-F1. (Inferred from the code; no leading explanatory comment is present.)

Cell 21
Loads ImageNet-pretrained MobileNetV2 weights and replaces its original classification layer with an eight-class output layer. The cell calls the run_experiment utility for fine-tuning.

Cell 22
Reads the pretrained MobileNetV2 experiment history and displays the metrics from the epoch with the highest validation Macro-F1. (Inferred from the code; no leading explanatory comment is present.)

Cell 23
Defines KioskMultiNet, a custom CNN combining parallel multi-scale convolution branches, adaptive cross-scale feature fusion, CBAM attention and residual feature extraction.

Cell 24
Trains KioskMultiNet using class-weighted loss and the configured optimization strategy, continuing from a previously saved checkpoint and evaluating validation performance.

Cell 25
Defines and trains KioskRegionNet, which uses learnable spatial attention maps, pairwise region relationships and global feature fusion for eight-class facial expression recognition.

Cell 26
Defines and trains KioskFERNetDeep, a custom deep residual CNN with Squeeze-and-Excitation channel attention for eight-class facial expression recognition using 48×48 grayscale images.


END OF README
