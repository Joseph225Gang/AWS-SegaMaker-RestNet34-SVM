# SageMaker Notebook cells: run after model.tar.gz has been uploaded to S3.
import os, json, boto3, sagemaker
from sagemaker.pytorch import PyTorchModel

sess = sagemaker.Session()
role = sagemaker.get_execution_role()

# Reuse model_s3_uri created by your existing upload_data() cell.
# It should point to the model.tar.gz that contains these two files at its root:
# resnet34_cifar10.pth and svm_pipeline.joblib
print("Model artifact:", model_s3_uri)

# Create ./code/inference.py and paste the supplied inference.py into it.
# (If you downloaded the ZIP, extract it so this folder exists.)

pytorch_model = PyTorchModel(
    model_data=model_s3_uri,
    role=role,
    entry_point="inference.py",
    source_dir="code",
    framework_version="2.2.0",
    py_version="py310",
    sagemaker_session=sess,
)

endpoint_name = "resnet34-svm-cifar10-endpoint"

predictor = pytorch_model.deploy(
    initial_instance_count=1,
    instance_type="ml.m5.large",
    endpoint_name=endpoint_name,
)
print("Endpoint deployed:", endpoint_name)

# Test one image from your existing test_loader.
import numpy as np
sample_images, sample_labels = next(iter(test_loader))
one_image = sample_images[0].cpu().numpy().astype(np.float32)

runtime = boto3.client("sagemaker-runtime", region_name=sess.boto_region_name)
response = runtime.invoke_endpoint(
    EndpointName=endpoint_name,
    ContentType="application/json",
    Accept="application/json",
    Body=json.dumps({"image": one_image.tolist()}),
)
result = json.loads(response["Body"].read().decode("utf-8"))
prediction = result["predictions"][0]

true_id = int(sample_labels[0])
print("True label:", classes[true_id])
print("Predicted label:", prediction["class_name"])
print("Predicted class ID:", prediction["class_id"])

# Optional: test a batch of 5 images.
batch = sample_images[:5].cpu().numpy().astype(np.float32)
response = runtime.invoke_endpoint(
    EndpointName=endpoint_name,
    ContentType="application/json",
    Accept="application/json",
    Body=json.dumps({"instances": batch.tolist()}),
)
print(json.loads(response["Body"].read().decode("utf-8")))

# IMPORTANT: delete the endpoint after the demo to stop ongoing charges.
# predictor.delete_endpoint()
# predictor.delete_model()
