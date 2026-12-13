
# Food-101 Image Classification
## PDC Assignment 2 - FA23-BCS-144

**Student:** Momina Khalid  
**Student ID:** FA23-BCS-144  
**Dataset:** dansbecker/food-101  
**Model:** ResNet-50  
**Framework:** PyTorch  
**API:** Flask  
**Containerization:** Docker  
**CI/CD:** Jenkins  

---

## 1. Project Overview

This project implements an automated Food-101 image classification
system using a pretrained ResNet-50 convolutional neural network.

The system uses deterministic, stratified data splitting and
GPU-based model training through Kaggle.

The trained model is served through a Flask API and packaged
inside a Docker container.

Jenkins automates the model retraining and deployment workflow
when changes are pushed to the GitHub repository.

## 2. Dataset

Dataset: Food-101

Source: https://www.kaggle.com/datasets/dansbecker/food-101

Total images: 101,000  
Number of classes: 101

The assignment split is:

| Split | Percentage | Images |
|---|---:|---:|
| Training | 70% | 70,700 |
| Testing | 20% | 20,200 |
| Reserved | 10% | 10,100 |
| Total | 100% | 101,000 |

The reserved portion is not used for training or testing.

The supplied split.py script uses a deterministic seed to ensure
reproducible data allocation.

## 3. Model Training

Architecture: ResNet-50  
Pretrained weights: ImageNet  
Framework: PyTorch  
Training epochs: 15  
Batch size: 64  
Training platform: Kaggle GPU

The model is trained using the training split and evaluated
using the testing split.

Training produces:

- model.pt
- metrics.json
- classes.txt

## 4. Application Architecture

The Flask application exposes the following endpoints:

### GET /accuracy

Returns:

- accuracy
- model_version
- trained_on_batch
- gpus
- train_minutes
- student_id

### POST /predict

Accepts an uploaded image through the multipart form field:

image

Returns the predicted food class and confidence.

## 5. Running Locally

Install dependencies:

```bash
pip install -r app/requirements.txt
```

After downloading the trained model artifacts into the project
root, start the application:

```bash
cd app
python main.py
```

Application:

http://localhost:5000

Accuracy:

http://localhost:5000/accuracy

Prediction:

```bash
curl -X POST \
  -F "image=@food.jpg" \
  http://localhost:5000/predict
```

## 6. Docker

Build the image from the project root:

```bash
docker build -t momnakhalid/fa23-bcs-144-food101 .
```

Run:

```bash
docker run -d \
  --name food101-api \
  -p 5000:5000 \
  momnakhalid/fa23-bcs-144-food101
```

Test:

```bash
curl http://localhost:5000/accuracy
```

## 7. Jenkins CI/CD

GitHub push events trigger the Jenkins Freestyle job.

The intended automated workflow is:

1. Detect a GitHub push.
2. Clone the repository.
3. Prepare and upload the retraining batch to Kaggle.
4. Execute the Kaggle training job.
5. Retrieve the trained model and metrics.
6. Compare new accuracy with the currently deployed version.
7. Build and push the Docker image if accuracy improves.
8. Deploy the accepted model.
9. Reject the new model if accuracy does not improve.

## 8. Docker Hub

Docker Hub repository:

https://hub.docker.com/r/momnakhalid/fa23-bcs-144-food101

## 9. GitHub

Repository:

https://github.com/momna811/pdc-a2-fa23-bcs-144

## 10. Student Information

Student: MOMINA KHALID  
Registration: FA23-BCS-144
