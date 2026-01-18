from dataclasses import dataclass 
from src.logger import logging 
from src.exception import CustomException

from src.utils import save_obj
import sys 
from sklearn.model_selection import train_test_split
import os 
from src.utils import evaluate_model
from sklearn.ensemble import RandomForestRegressor,AdaBoostRegressor,GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR 

from xgboost import XGBRegressor
from catboost import CatBoostRegressor

@dataclass 
class ModelTrainerConfig:
    model_trainer_file_path:str=os.path.join("artifacts","model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Model training initiated")

            # ✅ CORRECT DATA SPLITTING
            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            models = {
                "RandomForestRegressor": RandomForestRegressor(),
                "DecisionTree": DecisionTreeRegressor(),
                "GradientBoost": GradientBoostingRegressor(),
                "LinearRegression": LinearRegression(),
                "KNeighborsRegressor": KNeighborsRegressor(),
                "XGBRegressor": XGBRegressor(),
                "CatBoostRegressor": CatBoostRegressor(verbose=False),
                "Support Vector Regressor": SVR(),
                "AdaBoostRegressor": AdaBoostRegressor()
            }

            model_report = evaluate_model(
                X_train, y_train, X_test, y_test, models
            )

            logging.info(f"Model report: {model_report}")

            # ✅ CORRECT BEST MODEL SELECTION
            best_model_score = max(model_report.values())
            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]

            best_model = models[best_model_name]

            # ✅ REFIT BEST MODEL
            best_model.fit(X_train, y_train)

            logging.info(
                f"Best model: {best_model_name} | R2 Score: {best_model_score}"
            )

            save_obj(
                file_path=self.model_trainer_config.model_trainer_file_path,
                obj=best_model
            )

            return best_model_name, best_model_score

        except Exception as e:
            logging.info("Exception occurred at Model Trainer stage")
            raise CustomException(e, sys)
