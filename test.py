import boto3
import sagemaker

sess = sagemaker.Session()
sm_client = sess.sagemaker_client

endpoint_name = "resnet34-svm-cifar10-endpoint"

try:
    response = sm_client.describe_endpoint(
        EndpointName=endpoint_name
    )

    status = response["EndpointStatus"]

    print("Endpoint:", endpoint_name)
    print("Status:", status)

    if status == "InService":
        print("Endpoint is ready. No deployment needed.")

    elif status in ("Creating", "Updating"):
        print("Endpoint is still starting or updating.")

    else:
        print("Endpoint status requires attention:", status)

except Exception as e:
    print("Cannot find or access Endpoint:", e)