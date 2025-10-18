from sklearn import tree #imports decision tree
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

#import several different ML algorithms
#from sklearn import 

#training data sets
#[height, weight, shoe size] 
train_X = [
    [181,80,44],
    [177, 70, 43],
    [160, 60, 38],
    [154, 54, 37],
    [166, 65, 40],
    [190, 90, 47],
    [175, 64, 39],
    [177, 70, 40],
    [159, 61, 40], 
    [171, 75, 42],
    [181, 85, 43]]

train_Y = ['male', 'female', 'female', 'female', 'male', 'male', 'male', 'female', 'male', 'female', 'male']

tclf = tree.DecisionTreeClassifier()
tclf = tclf.fit(train_X, train_Y)

log = LogisticRegression()
log = log.fit(train_X, train_Y)

knn = KNeighborsClassifier(n_neighbors=5)
knn = knn.fit(train_X, train_Y)

#test data sets
test_X = [
    [185, 88, 45],
    [158, 55, 37],
    [172, 72, 42],
    [161, 59, 39],
    [176, 74, 43],
    [155, 53, 37],
    [188, 92, 47],
    [167, 63, 40],
    [170, 66, 41],
    [164, 60, 39]
]

test_Y = ['male', 'female', 'male', 'female', 'male', 'female', 'male', 'female', 'male', 'female']

#tracks how many points they correctly predict
tclf_results = 0 
log_results = 0
knn_results = 0

for i in range(10):
    if tclf.predict([test_X[i]]) == test_Y[i]:
        tclf_results += 1
    if log.predict([test_X[i]]) == test_Y[i]:
        log_results += 1
    if knn.predict([test_X[i]]) == test_Y[i]:
        knn_results += 1

if (tclf_results > log_results) and (tclf_results > knn_results):  
    print("Decision Tree is the best classifier!", tclf_results, " Correct Results!") 
elif (log_results > tclf_results) and (log_results > knn_results):
    print("Logistric Regression is the best classifier!", log_results, " Correct Results!")
elif (knn_results > tclf_results) and (knn_results > log_results):
    print("KNearestNeighbor is the best classier!", knn_results, " Correct Results!")
else:
    print("There's a tie!")
