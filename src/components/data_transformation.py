from src.logger import logging
from src.exception import CustomException 

import pandas as pd 
import numpy as np 
from sklearn.compose import ColumnTransformer 
from sklearn.impute import SimpleImputer 
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder,StandardScaler
import sys 

import os 
from dataclasses import dataclass 
import numpy as np

from src.utils import save_obj

@dataclass
class DataTransformationConfig:
    preprocessor_file_path:str=os.path.join("artifacts","preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.preprocessor_config=DataTransformationConfig()

    def get_datatransformation_obj(self):
        try:
            numerical_cols=['Month', 'Day']
            categorical_cols=['Ozone', 'Solar.R', 'Wind']

            num_pipeline=Pipeline(
                steps=[
                    ('imputer',SimpleImputer(strategy='median')),
                    ('scalar',StandardScaler())
                ]
            )
            cat_pipeline=Pipeline(
                steps=[
                    ('imputer',SimpleImputer(strategy='most_frequent')),
                    ("scalar",SimpleImputer())
                ]
            )

            preprocessor=ColumnTransformer([
                ('num_pipeline',num_pipeline,numerical_cols),
                ('cat_pipeline',cat_pipeline,categorical_cols)
            ])

            return preprocessor 
            logging.info("Pipeline Intiaited")
        except Exception as e:
            logging.info("Exception occured at data transformation")
            raise CustomException(e,sys)    
    
    def initiate_data_transformation(self,train_path,test_path):
        try:
            train_df=pd.read_csv(train_path)
            test_df=pd.read_csv(test_path)

            logging.info("Reading train and test data is completed")
            logging.info(f"Train dataframe head :\n{train_df.head().to_string()}")
            logging.info(f"Test Dataframe head:\n{test_df.head().to_string()}")

            logging.info("obtaining preprocessor obj")

            preprocessor_obj=self.get_datatransformation_obj()

            target_column_name='Temp'
            drop_columns=[target_column_name]

            input_feature_train_df=train_df.drop(columns=drop_columns,axis=1)
            target_feature_train_df=train_df[target_column_name]

            input_feature_test_df=test_df.drop(columns=drop_columns,axis=1)
            target_feature_test_df=test_df[target_column_name]

            logging.info("applying preprocessing object on test and train data")

            input_feature_train_arr= preprocessor_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor_obj.transform(input_feature_test_df)


            train_arr=np.c_[input_feature_train_arr,np.array(target_feature_train_df)]
            test_arr=np.c_[input_feature_test_arr,np.array(target_feature_test_df)]

            save_obj(
                file_path=self.preprocessor_config.preprocessor_file_path,
                obj=preprocessor_obj
            )



            return(
                train_arr,
                test_arr,
                self.preprocessor_config.preprocessor_file_path
            )
        


        except Exception as e:
            logging.info("Exception occured at initiate datatransformation stage")
            raise CustomException(e,sys)



