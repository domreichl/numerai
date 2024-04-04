import mlflow

experiment_id = mlflow.create_experiment(name="A", artifact_location="./AA", tags=[])


def create_run(name: str, params: dict, metrics: dict, experiment_id: str = None):
    with mlflow.start_run(run_name=name, experiment_id=experiment_id) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        # for k, v in params.items():
        #     mlflow.log_param(k, v)
        # for k, v in metrics.items():
        #     mlflow.log_metric(k, v)
        mlflow.log_artifact(
            local_path="model_file.txt", artifct_path="models/model.txt"
        )
        mlflow.log_artifacts(local_path="../model_dir", artifact_path="models")
        # artifacts can also be csv, json, etc. files
        mlflow.log_dict(some_dictionary, file_path)
        mlflow.log_table(df, file_path)
        mlflow.log_figure(some_fig, file_path)
        mlflow.log_image(img_object, file_path)
        mlflow.set_tag("algorithm", "lightgbm")
        mlflow.set_tags({"algorithm": "lightgbm"})

    print(run.info.run_id)
    print(run.info.experiment_id)


model_uri = f"runs:/{run_id}/{artifact_name}"

mlflow.pyfunc.load_model()

mlflow.register_model(model_uri, name=model_name)

mlflow.lightgbm.load_model(model_uri, dst_path)
mlflow.lightgbm.log_model(lgb_model, artifact_path)
mlflow.lightgbm.save_model(lgb_model, path)
mlflow.catboost.load_model(model_uri, dst_path)
mlflow.catboost.log_model(lgb_model, artifact_path)
mlflow.catboost.save_model(lgb_model, path)

from mlflow import MlflowClient

client = MlflowClient()
client.create_model_version(
    name=model_name, source=artifact_path, run_id=run_id, descriptin="some text"
)
client.set_model_version_tag(name=model_name, verion=1, key="tag1", value="value1")
client.transition_model_version_stage(name=model_name, version=1, stage="Staging")
client.transition_model_version_stage(name=model_name, version=1, stage="Production")
client.transition_model_version_stage(name=model_name, version=1, stage="Archived")
client.create_registered_model(model_name)
