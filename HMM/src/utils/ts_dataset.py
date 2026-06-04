import torch
import pickle
import numpy as np
from torch.utils.data import Dataset


class ObjectDict(dict):
    """
    Interface similar to an argparser.
    """

    def __init__(self):
        super().__init__()

    def __setattr__(self, attr, value):
        self[attr] = value
        return self[attr]

    def __getattr__(self, attr):
        if attr.startswith("_"):
            # https://stackoverflow.com/questions/10364332/how-to-pickle-python-object-derived-from-dict
            raise AttributeError
        return dict(self)[attr]

    @property
    def __dict__(self):
        return dict(self)


class TimeseriesDataset(Dataset):
    """
    Custom Dataset subclass.
    Serves as input to DataLoader to impute time series sequences.
    DataLoader using this dataset will output batches of `(batch_size, seq_len, day_len, n_features)` shape.
    Suitable as an input to RNNs.
    """

    def __init__(self, X: list, hparams: ObjectDict, add_posteriors=True,only_posteriors=False,log_probs=False):
        """
        Class initializer.
        Args:
            X_temp (list): half-hourly observation sequences
            y (list): list of target labels
            hparams (ObjectDict): dictionary of necessary parameters
        """
        self.add_posteriors= add_posteriors
        self.log_probs=log_probs
        self.only_posteriors=only_posteriors

        self.X = X
        # self.hmm = pickle.load(open(hparams.hmm_path, 'rb'))
        self.hmm = pickle.load(open(hparams['hmm_path'], 'rb'))

        self.hparams = hparams

    

    def __len__(self):
        return self.X.__len__()

    def __getitem__(self, index):
        """
        Get item from X and y for the data loader.
        Args:
            index (int): index of the item to get
        Returns: 
            observation sequence, label and sequence length pair at 'index'
        """
        # this in you case will contain the emotion labels in the last column
        x_i = self.impute_missing_data_from_hmm(self.X[index])

        # we get the length of the sequence
        x_len = len(x_i)

        # pad and return
        x_i_pad = self.hparams['pad_token'] * \
            np.ones((self.hparams['seq_len'], x_i.shape[1]))
        x_i_pad[-x_i.shape[0]:, :] = x_i[:self.hparams['seq_len']]

        return torch.tensor(x_i_pad[:, :-1]), torch.tensor(x_i_pad[:, -1]), torch.tensor(x_len)

    def impute_missing_data_from_hmm(self, obs_seq):
        """
            Function to perform data imputation on the observation sequences.
            For this a pre-trained HMM model is used. We decode the observation sequences
            with the HMM using the Viterbi algorithm, then for each time step, we draw
            samples from the corresponding state and fill in the missing values from the sample.
            As an extra feature we add the posterior probabilities of the imputed
            observation sequence.
            Args:
                obs_seqs (np.ndarray): observation sequence with missing values
            Returns:
                feature_seq (np.ndarray): imputed observation sequence with or without posteriors
        """
        # decode observation sequence
        state_seq = self.hmm.decode([obs_seq], algorithm="viterbi")[1][0]
        # print("State sequence: {}".format(state_seq))
        imp_seq = obs_seq.copy()
        for t, obs in enumerate(imp_seq):
            # create mask for NaN values in the observation
            nan_mask = np.isnan(obs)
            if np.any(nan_mask):
                # generate a sample from the state and make sure they are all positive
                sample = self.hmm._generate_sample_from_state(state_seq[t])
                #print("Sample {}".format(sample))
                #print("Sample[nan_mask] {}".format(sample[nan_mask]))
                

                imp_seq[t][nan_mask] = sample[nan_mask]
                # fill in missing values from the generated sample
                #print("masked_seq[t] {}".format(imp_seq[t]))
                #print("masked_seq[t][nan_mask] {}".format(imp_seq[t][nan_mask]))

        if self.add_posteriors:
            # compute the posteriors for the sequence
            # posteriors = self.hmm.score_samples([obs_seq])[0]
            # print('Observation sequences')
            # print(obs_seq)
            # print('')
            posteriors = self.hmm.score_samples([obs_seq])

            if self.log_probs:
                predict_probas=np.log(self.hmm.predict_proba([obs_seq]))
            else:
                predict_probas=self.hmm.predict_proba([obs_seq])

            


            # we remove the label column, so that we can stick  it back to the end of the matrix
            labels = obs_seq[:, -1].reshape(-1, 1)

            # print('imp_seq: ', imp_seq[:, :-1])
            # print('posteriors: ', posteriors)
            # print('labels: ', labels)
            # print('predict_proba:',predict_probas[0])
            # print('predict_proba:',predict_probas[0])

            if not self.only_posteriors:
                # append the posteriors to the features
                feature_seq = np.hstack((imp_seq[:, :-1], predict_probas[0], labels)).astype(
                    np.float64
                )
            else:
                feature_seq = np.hstack(
                    (predict_probas[0], labels)).astype(np.float64)
        else:
            feature_seq = imp_seq.astype(np.float64)
            print(feature_seq)

        return feature_seq
