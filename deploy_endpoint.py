import sagemaker
from botocore.exceptions import ClientError
from sagemaker.deserializers import JSONDeserializer
from sagemaker.pytorch import PyTorchModel
from sagemaker.serializers import JSONSerializer

sess = sagemaker.Session()
role = sagemaker.get_execution_role()
sm_client = sess.sagemaker_client
endpoint_name = "resnet34-svm-cifar10-endpoint"

# 1. 刪除舊 Endpoint（若不存在略過）
try:
    sm_client.delete_endpoint(EndpointName=endpoint_name)
    sm_client.get_waiter("endpoint_deleted").wait(EndpointName=endpoint_name)
except ClientError as e:
    if "Could not find endpoint" not in str(e):
        raise

# 2. 刪除同名的 EndpointConfig（關鍵：這是剛才擋住的資源）
try:
    sm_client.delete_endpoint_config(EndpointConfigName=endpoint_name)
    print("Deleted existing EndpointConfig:", endpoint_name)
except ClientError as e:
    if "Could not find endpoint configuration" not in str(e):
        raise

# 3. 刪除同名的 Model（若存在也一併清掉）
try:
    sm_client.delete_model(ModelName=endpoint_name)
    print("Deleted existing Model:", endpoint_name)
except ClientError as e:
    if "Could not find model" not in str(e):
        raise


# 4. 重新建立並部署
model_data_s3 = f"s3://{sess.default_bucket()}/resnet34-svm-cifar10/model/model.tar.gz"

pytorch_model = PyTorchModel(
    model_data=model_data_s3,
    role=role,
    entry_point="inference.py",
    source_dir="code",
    framework_version="2.1",
    py_version="py310",
    sagemaker_session=sess,
)

predictor = pytorch_model.deploy(
    initial_instance_count=1,
    instance_type="ml.m5.large",
    endpoint_name=endpoint_name,
    serializer=JSONSerializer(),
    deserializer=JSONDeserializer(),
)
predictor.accept = "application/json"