import gc

from config import Config
from data.data_setter import DataSetter
from data.data_setter import DataSetterConfig
from model.model_trainer import ModelTrainer
from model.model_trainer import ModelTrainerConfig
from model.training_setter import CustomModel
from model.training_setter import TrainingSetter
from model.training_setter import TrainingSetterConfig
import pytest
import torch
from torch.utils.data import DataLoader


_CONFIG = Config()
_ENVIRONMENT = _CONFIG.environment
_PATH = _CONFIG.path
_LABEL = _CONFIG.label
_IMAGE = _CONFIG.image
_MODEL = _CONFIG.model

TEST_MODEL_NAME = "convnext_base"
_TEST_MODEL = _MODEL[TEST_MODEL_NAME]


@pytest.fixture(autouse=True)
def model_trainer_config_set():
    seed = _ENVIRONMENT["seed"]
    images_dir = str(_PATH["images"])
    chexpert_labels_path = str(_PATH["chexpert_labels_path"])
    chexpert_label_list = _LABEL["chexpert_label_list"]
    image_transform_set = _IMAGE
    model_parameter_path = str(
        _MODEL["common"]["model_parameter_dir"] 
        / _TEST_MODEL["model_parameter_file_name"]
    )
    warm_up = _TEST_MODEL["warm_up"]
    warm_up_epochs = _TEST_MODEL["warm_up_epochs"]
    training_epochs = _TEST_MODEL["training_epochs"]
    batch_size = _TEST_MODEL["batch_size"]
    weight_decay = _TEST_MODEL["weight_decay"]
    minimum_scheduler_learning_rate = _TEST_MODEL["minimum_scheduler_learning_rate"]
    num_workers = _TEST_MODEL["num_workers"]

    data_setter = DataSetter(
        DataSetterConfig(
            images_dir=images_dir, 
            chexpert_label_list=chexpert_label_list, 
            chexpert_labels_path=chexpert_labels_path, 
            seed=seed, 
            image_transform_set=image_transform_set, 
            batch_size=batch_size, 
            num_workers=num_workers, 
        )
    )
    data_setter_outputs = data_setter.work(test=True)
    train_loader = data_setter_outputs["train_loader"]
    validation_loader = data_setter_outputs["validation_loader"]
    test_loader = data_setter_outputs["test_loader"]

    training_setter = TrainingSetter(
        TrainingSetterConfig(
            model_name=TEST_MODEL_NAME, 
            weight_decay=weight_decay, 
            warm_up=warm_up, 
            train_labels=train_loader.dataset.table, # Approach to table of CustomDataset
            chexpert_label_list=chexpert_label_list, 
            epochs=training_epochs, 
            minimum_scheduler_learning_rate=minimum_scheduler_learning_rate, 
        )
    )
    training_setter_outputs = training_setter.work()
    model = training_setter_outputs["model"]
    optimizer = training_setter_outputs["optimizer"]
    device = training_setter_outputs["device"]
    criterion = training_setter_outputs["criterion"]
    scheduler = training_setter_outputs["scheduler"]

    return {
        "model": model, 
        "device": device, 
        "train_loader": train_loader, 
        "validation_loader": validation_loader, 
        "test_loader": test_loader, 
        "criterion": criterion, 
        "optimizer": optimizer, 
        "warm_up_epochs": warm_up_epochs, 
        "training_epochs": training_epochs, 
        "model_parameter_path": model_parameter_path, 
        "chexpert_label_list": chexpert_label_list, 
        "scheduler": scheduler, 
    }


class TestModelTrainer:

    @pytest.fixture(autouse=True)
    def setUp(self, model_trainer_config_set):

        self.training_setter = TrainingSetter(training_setter_config=None)
        self.model_trainer = ModelTrainer(
            ModelTrainerConfig(**model_trainer_config_set)
        )
        self.batch_size = _TEST_MODEL["batch_size"]
        self.model_name = "convnext_base"
        self.chexpert_label_list = _LABEL["chexpert_label_list"]
        self.num_classes = len(self.chexpert_label_list)
        self.model_parameter_path = model_trainer_config_set["model_parameter_path"]
        self.device = model_trainer_config_set["device"]
        self.test_loader = model_trainer_config_set["test_loader"]

    # def test_warm_up_model(self):
    #     pass

    # def test_train_model(self):
    #     pass

    # def test_evaluate_model(self):
    #     pass

    def test_model_IO(self):
        model_input = self.model_trainer.train_model_config["train_loader"]
        assert isinstance(model_input, DataLoader)

        images: torch.Tensor
        labels: torch.Tensor
        images, labels = next(iter(model_input))
        assert images.shape == (self.batch_size, 3, 384, 384)
        assert labels.shape == (self.batch_size, self.num_classes)
        assert labels[0].dtype == torch.float32 # Check __getitem__ in CustomDataset

        # To generate model parameter file on pre-defined and test below functions
        # - warm_up_model, train_mode, evaluate_model
        self.model_trainer.work()

        gc.collect()
        torch.cuda.empty_cache()

        model = self.training_setter.select_model(self.model_name, self.num_classes)
        model_parameter_path = self.model_parameter_path
        model.load_state_dict(torch.load(model_parameter_path))

        model.to(self.device)
        model.eval()
        images, labels = next(iter(self.test_loader))
        images = images.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True) 

        model_output: torch.Tensor
        model_output = model(images)
        assert model_output.shape == (self.batch_size, self.num_classes)
