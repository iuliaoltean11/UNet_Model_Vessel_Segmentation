Steps:
- Preprocess all images to have contrast
- Follow for CLAHE method for contrast, Median Filters, Gaussian, but CLAHE is fine; try grayscale if you want
- Preprocess all images but NOT the masks!!! from test, train and validation folders
- create the structure of the model (follow my files)
- create the training file (train is for each epoch and at the end of the epoch you will evaluate the model with the validation file)
- search for activation function, attention blocks, augmentation methods, LR.
- see the evaluation metrics that i used
- test and create graphics for training to understand if you have over/under-fitting.
