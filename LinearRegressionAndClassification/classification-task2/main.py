import time
import json
import pandas as pd
import numpy as np
from pandas import DataFrame

from sklearn.metrics import accuracy_score
from typing import List
from sklearn.preprocessing import StandardScaler

def predict(df_train_labels: List, df_input_vectors: DataFrame, radius: float, dist_matrix: np.array) -> List:
    """
    This function predicts the labels for the validation data using the NNR algorithm.
    :param df_train_vectors: The training data vectors
    :param df_train_labels: The training data labels
    :param df_validate_vectors: The validation data vectors
    :param radius: The radius for the NNR algorithm
    :param dist_matrix: The distance matrix between training and validation data
    :return: A list of predicted labels for the validation data
    """
    df_validate_predicted = []
    for i in range(len(df_input_vectors)):
        neighbors = np.where(dist_matrix[i] <= radius)[0]
        if len(neighbors) == 0:
            df_validate_predicted.append(-1)
        else:
            neighbor_labels = np.array(df_train_labels)[neighbors].flatten()
            # Use np.unique with return_counts to find the most common label
            values, counts = np.unique(neighbor_labels, return_counts=True)
            most_common_label = values[np.argmax(counts)]
            df_validate_predicted.append(most_common_label)
    return df_validate_predicted

def get_optimal_radius(df_train_vectors: DataFrame, df_validate_vectors: DataFrame, df_train_labels: List, df_validate_labels: List, possible_radius: np.array) -> float:
    optimal_accuracy = 0
    optomal_radius = 0
    dist_matrix = np.linalg.norm(df_validate_vectors[:, np.newaxis] - df_train_vectors, axis=2)

    for radius in possible_radius:
       df_validate_predicted= predict(df_train_labels, df_validate_vectors, radius, dist_matrix)
       accuracy = accuracy_score(df_validate_labels, df_validate_predicted)
       if accuracy > optimal_accuracy:
            optimal_accuracy = accuracy
            optimal_radius = radius

    return optimal_radius
             
def get_possible_radius(df_train_vectors: DataFrame) -> List:
    """
    This function computes the possible radius values for the NNR algorithm.
    :param df_train_vectors: The training data vectors
    :return: A list of possible radius values
    """ 
    dist_matrix = np.linalg.norm(df_train_vectors[:, np.newaxis] - df_train_vectors, axis=2)
    dist_list = dist_matrix[np.triu_indices(len(df_train_vectors), k=1)]
    distance_mean = np.mean(dist_list)
    std = np.std(dist_list)
    possible_radius = np.arange(distance_mean - 2 * std, distance_mean , std / 50)
    return possible_radius

def classify_with_NNR(data_trn: str, data_vld: str, df_tst: DataFrame) -> List:
    #  the data_tst dataframe should only(!) be used for the final predictions your return
    print(f'starting classification with {data_trn}, {data_vld}, predicting on {len(df_tst)} instances')
    # 1. load the training and validation data
    df_train = pd.read_csv(data_trn)
    df_validate = pd.read_csv(data_vld)
    # 2. preprocess the data
    df_train_vectors, df_validate_vectors, df_train_labels, df_validate_labels, df_tst_vectors = preprocess_data(df_tst, df_train, df_validate)
    # 3. train the model
    possible_raidus = get_possible_radius(df_train_vectors)
    optimal_radius = get_optimal_radius(df_train_vectors, df_validate_vectors, df_train_labels, df_validate_labels, possible_raidus)
    # 4. predict the labels for the test data
    dist_matrix = np.linalg.norm(df_tst_vectors[:, np.newaxis] - df_train_vectors, axis=2)
    predictions = predict(df_train_labels, df_tst_vectors, optimal_radius, dist_matrix)
    return predictions

def preprocess_data(df_tst, df_train, df_validate):
    df_train_vectors = df_train.drop(['class'], axis=1)
    df_validate_vectors = df_validate.drop(['class'], axis=1)
    df_train_labels = df_train['class'].values
    df_validate_labels = df_validate['class'].values
    scaler = StandardScaler()
    df_train_vectors = scaler.fit_transform(df_train_vectors)
    df_validate_vectors = scaler.transform(df_validate_vectors)
    df_tst_vectors = scaler.transform(df_tst)
    return df_train_vectors, df_validate_vectors, df_train_labels, df_validate_labels, df_tst_vectors


# todo: fill in your student ids
students = {'id1': '206619777', 'id2': '206490351'}

if __name__ == '__main__':
    start = time.time()

    with open('config.json', 'r', encoding='utf8') as json_file:
        config = json.load(json_file)

    df = pd.read_csv(config['data_file_test'])
    predicted = classify_with_NNR(config['data_file_train'],
                                  config['data_file_validation'],
                                  df.drop(['class'], axis=1))

    labels = df['class'].values
    if not predicted:  # empty prediction, should not happen in your implementation
        predicted = list(range(len(labels)))

    assert(len(labels) == len(predicted))  # make sure you predict label for all test instances
    print(f'test set classification accuracy: {accuracy_score(labels, predicted)}')

    print(f'total time: {round(time.time()-start, 0)} sec')
