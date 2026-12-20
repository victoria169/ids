import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

np.random.seed(67)
n_samples = 10000

#specific features that can suggest an attack depending on their numerical value
login_failures = np.random.poisson(lam=1.2, size=n_samples) 
#lam represents lamda = the average rate per connection, feel free to search up poisson distribution formula
connection_duration = np.random.exponential(scale=12.0, size=n_samples)
#scale means average duration

bytes_sent = np.random.lognormal(mean=7.0, sigma=1.2, size=n_samples)
#mean is mean of underlying normal distribution lnx, sigma is standard dev of lnx
#total amount of data sent, each of which are sent in a packet
packet_count = np.maximum(1, (bytes_sent/500.0)+np.random.normal(0,1.5,size=n_samples)).round()
#assumes that every packet contians 500.0 bytes, random adds noise to mimick realistic network variation
#different ratios can indicate different attacks (search it)
bytes_per_packet = bytes_sent/np.maximum(packet_counts,1)
#characteristics indicative of attack
tiny_packet_flood = np.where(bytes_per_packet < 120,1.0,0.0) #defines a binary switch 0/1
heavy_payload = np.where(bytes_per_packet > 1200,0,8,0.0) #same thing but 0.8 gives a log odds boost


protocol = np.random.choice(["tcp","udp","icmp"], size=n_samples, p=[0.70,0.20,0.10])
#tcp, udp, and icmp are traffie features that can indicate risk but are not a 100% guarantee of an attack, these are the type of network langauge the connection use
#p represents the probability that one network will be chosen over the others
#tcp, etc themselves are networking protocols that handle how data moves and how network reports problems

#random noise
services = [f"svc_{i}" for i in range(15)]
svc_probs = np.array([0.30,0.20,0.15,0.10,0.08,0.05,0.03,0.02,0.02,0.015,0.01,0.01,0.005,0.005,0.005])
service = np.random.choice(services, size=n_samples,p=svc_probs)
#label random services
#define probabilies that the services appear in traffic with purposeful skew corresponding to each label
#randomly picks a service for each sample using weighted probablities
#tests whether lightgbm overfits rare categories

#add more random noise
#purpose is to see if lightgbm wastes splits on useless random noise
noise_cols = {f"noise{i}": np.random.uniform(0,1,size=n_samples) for i in range(41)}
#adds random columns to the rows of the sample network connections

X = pd.DataFrame({
    "login_failures": login_failures,
    "connection_duration": connection_duration,
    "bytes_sent": bytes_sent,
    "packet_coiunt": packet_count,
    "protocol": protocol,
    "service": servce,
    **noise_cols
})
X["protocol"] = X["protocol"].astype("category")
X["service"] = X["service"].astype("category")

#udp is least likely to be attack and icmp is most likely to be attack
protocol_risk = X["protocol"].map({"tcp": 0.6, "udp": -0.3, "icmp": 1.1}).astype(float)

#right now these features are js blank variables but can later assign them things like connection duration, byte counts, failed login counts, etc
#note that there are multiple different "features" that can point to an attack
#the features above this code are protocols, but other features should be added to increase deduction ability
logit = (
    -3.2  # baseline log odds when features and ref protocol effect is 0; starts low to keep overall attack prevalence 15% 
    + 0.45 * login_failures #positive, increases attack probability but not by much (look at multiplier)
    + 0.03 * np.clip(connection_duration,0,60) 
    #clip forces every value into range [0,60], single outlier can't blow up logit
    + 0.35 * np.log1p(bytes_sent) - 2.4 #centered around ln(bytes)=7.0, -2.4 zeros the value
    #log1p function compresses huge skewed byte transfers onto a gentle scale also makes sure you never get log(0)
    + protocol_risk
    + np.where((login_failures>=4) & (protocol == "icmp"), 1.2, 0.0) #interaction between login failures and protocol type
    + tiny_packet_flood
    + heavy_payload
    + np.random.normal(0,0.6,size=n_samples) #noise
)

#converts each sample's risk (logit) into attack probability
attack_prob = 1.0 / (1.0 + np.exp(-logit))
#flips a weighted coin to assign final label for attack
y = np.random.binomial(n=1, p=attack_prob)

#x is the given input features and y is the answer (either 0 or 1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 67, stratify = y)

training_data = lgb.Dataset(X_train, label = y_train)
testing_data = lgb.Dataset(X_test, label = y_test, reference = training_data)

params = {
    'objective': 'binary',
    'metric': ['binary_logloss', 'auc'],
    'boosting_type': 'gbdt',
    'learning_rate': 0.03,
    'num_leaves': 15,
    'max_depth': -1,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'is_unbalance': True,
    'random_state': 67,
    'verbosity': -1,
    'min_data_in_leaf': 40,
    'min_sum_hessian_in_leaf': 0.1,
    'min_gain_to_split': 0.0
}

num_round = 1000

callbacks = [
    lgb.early_stopping(stopping_rounds=50),
    lgb.log_evaluation(period=50)
]
num_round = 1000
callbacks = [lgb.early_stopping(stopping_rounds=50),lgb.log_evaluation(period=50)]

model = lgb.train(
    params,
    training_data,
    num_boost_round = num_round,
    valid_sets = [training_data, testing_data],
    callbacks = callbacks
)

y_pred_probs = model.predict(X_test, num_iteration = model.best_iteration)
y_pred = (y_pred_probs >= 0.44).astype(int)

print(classification_report(y_test, y_pred))
print(f"ROC-AUC Score: {roc_auc_score(y_test,y_pred_probs):.4f}")

#how to read results (kinda)
#0=normal traffic and 1=attack
#precision is how often the model is correct when predicting 0 or 1
    #e.g. if the precision for 0 is 0.78 that means 78% of the time the model correctly identified normal traffice
        #the other 22% of the time it wrongly flagged attacks as normal traffic
#recall is out of all 0 or 1 what fraction did the model catch
#f1 is harmoic mean of precision and recall; how good the score is depends on how balanced your dataset is
#micro avg is teh unweighted simple average across classes
#weight average is the weighted average across classes (based on support)
    #support for both shows how many samples were used as tests (the rest are for training)
#support is the actual number of attacks that were either 0 or 1
#roc-auc [0.50,1.00] where 0.50 is guessing and 1.00 is perfect classification
