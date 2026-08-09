import numpy as np
import torch
from torch.utils.data import Dataset
import numpy as np
from sklearn.model_selection import train_test_split
#____________________________________________________________________________________________________________________________________________________________________


casio = np.load(r"../data/slot_sequences.npy",allow_pickle=True) 

CLASSES = 20

pre_seq_length = 10

aft_seq_length = 1

batch_size = 6

input_shape = [pre_seq_length ,1 , 100, 100]

rod = list()

for i in casio:
    dodo = list()
    for j in i:
        dodo.append(j[0])
    rod.append(dodo)
    
labels = np.array(rod)

rod = list()

for i in casio:
    dodo = list()
    for j in i:
        dodo.append(j[1])
    rod.append(dodo)
    
datasettt = np.array(rod)
print(datasettt.shape)
datasettt = np.expand_dims(datasettt, axis=-1)

input_length = 10
output_length = 1

num_videos, num_frames, num_features = labels.shape

num_videos, num_frames, height, width, channels = datasettt.shape

X_label, y_label = [], []

Xtest_label, ytest_label = [], []

X, y = [], []

Xtest, ytest = [], []

for video in range(num_videos):

    for start_idx in range(num_frames - input_length - output_length + 1):

        if labels[video, start_idx + input_length:start_idx + input_length + output_length][0][1] == "week 49":

            Xtest_label.append(labels[video, start_idx:start_idx + input_length])
            ytest_label.append(labels[video, start_idx + input_length:start_idx + input_length + output_length])

            Xtest.append(datasettt[video, start_idx:start_idx + input_length])
            ytest.append(datasettt[video, start_idx + input_length:start_idx + input_length + output_length])

        else:
            X_label.append(labels[video, start_idx:start_idx + input_length])
            y_label.append(labels[video, start_idx + input_length:start_idx + input_length + output_length])

            X.append(datasettt[video, start_idx:start_idx + input_length])
            y.append(datasettt[video, start_idx + input_length:start_idx + input_length + output_length])


X_label = np.array(X_label)
y_label = np.array(y_label)
Xtest_label = np.array(Xtest_label)
ytest_label = np.array(ytest_label)

np.save("../data/Xtest_label.npy",Xtest_label)
np.save("../data/ytest_label.npy",ytest_label)


X = np.array(X) / CLASSES
y = np.array(y) / CLASSES

X = np.transpose(X, (0, 1, 4, 2, 3))
y = np.transpose(y , (0, 1, 4, 2, 3))

Xtest = np.array(Xtest) / CLASSES
ytest = np.array(ytest) / CLASSES

X_test = np.transpose(Xtest, (0, 1, 4, 2, 3))
Y_test = np.transpose(ytest , (0, 1, 4, 2, 3))


X_train, X_val, Y_train, Y_val = train_test_split(X, y, test_size=0.1, random_state=42, shuffle = True)

print(X_train.shape, Y_train.shape)
print(X_val.shape,Y_val.shape)
print(X_test.shape, Y_test.shape)


#____________________________________________________________________________________________________________________________________________________________________

class CustomDataset(Dataset):
    def __init__(self, X, Y, normalize=False, data_name='custom'):
        super(CustomDataset, self).__init__()
        self.X = X
        self.Y = Y
        self.mean = None
        self.std = None
        self.data_name = data_name

        if normalize:
            # get the mean/std values along the channel dimension
            mean = data.mean(axis=(0, 1, 2, 3)).reshape(1, 1, -1, 1, 1)
            std = data.std(axis=(0, 1, 2, 3)).reshape(1, 1, -1, 1, 1)
            data = (data - mean) / std
            self.mean = mean
            self.std = std

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, index):
        data = torch.tensor(self.X[index]).float()
        labels = torch.tensor(self.Y[index]).float()
        return data, labels
#______________________________________________________________________________________________________
train_set = CustomDataset(X=X_train, Y=Y_train)

val_set = CustomDataset(X=X_val, Y=Y_val)

test_set = CustomDataset(X=X_test, Y=Y_test)

dataloader_train = torch.utils.data.DataLoader(
    train_set, batch_size=batch_size, shuffle=True, pin_memory=True)

dataloader_val = torch.utils.data.DataLoader(
    val_set, batch_size=batch_size, shuffle=True, pin_memory=True)

dataloader_test = torch.utils.data.DataLoader(
    test_set, batch_size=batch_size, shuffle=False, pin_memory=True)
#______________________________________________________________________________________________________


custom_training_config = {
    'pre_seq_length': pre_seq_length,
    'aft_seq_length': aft_seq_length,
    'reverse_scheduled_sampling' : 0,
    'r_sampling_step_1' :25000,
    'r_sampling_step_2' :50000,
    'r_exp_alpha' :5000,
    # scheduled sampling
    'scheduled_sampling' :1,
    'sampling_stop_iter' :50000,
    'sampling_start_value' :1.0,
    'sampling_changing_rate' :0.00002,
    'total_length': pre_seq_length + aft_seq_length,
    'batch_size': batch_size,
    "sched" : 'onecycle',
    'val_batch_size': batch_size,
    'epoch': 300,
    'lr': 1e-4,
    'metrics': ['mse','mae'],#, 'psnr','rmse','ssim','lpips'

    'ex_name': 'custom_exp',
    'dataname': 'custom',
    'in_shape': [10,1, 100, 100],
}

custom_model_config = {
    # For MetaVP models, the most important hyperparameters are:          32128,128,128
    # N_S, N_T, hid_S, hid_T, model_type
    'method': 'PredRNNpp',
    # Users can either using a config file or directly set these hyperparameters
    # 'config_file': 'configs/custom/example_model.py',
    # Here, we directly set these parameters
    'num_hidden' :'128,128,128,128,128,128',
    'filter_size' :5,
    'stride' :1,
    'patch_size' :4,
    'layer_norm' :0,
    # 'test' : "True"
}

from openstl.api import BaseExperiment
from openstl.utils import create_parser, default_parser
args = create_parser().parse_args([])
config = args.__dict__
# update default parameters
default_values = default_parser()
for attribute in default_values.keys():
    if config[attribute] is None:
        config[attribute] = default_values[attribute]
# update the training config
config.update(custom_training_config)
# update the model config
config.update(custom_model_config)

exp = BaseExperiment(args, dataloaders=(dataloader_train, dataloader_val, dataloader_test)) #strategy='dp')

print('>'*35 + ' training ' + '<'*35)
f = exp.train()

print('>'*35 + ' testing  ' + '<'*35)
exp.test()

