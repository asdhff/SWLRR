clc;
clear;
addpath ./cluster_measure
addpath ./Synthetic_data

%data loading
load('Twolines.mat')       
n = size(data{1},2);
numClust = length(unique(gt)); %true label

%parameters
Par.toler = 1e-3;
Par.rho = 1.5;
mu = 0.2;
Par.maxIter = 50;
Par.lambda_1 = 1e-3;   
Par.lambda_2 = 1e-1;   
Par.gamma = 1.05;  

[p,n] = size(data{1});
[Z,C,J,w,con,obj,iter] = SWLRR(data, Par, mu);  
A = (abs(Z)+abs(Z'))/2;
label = SpectralClustering(A, numClust); %label learned by SWLRR
result = Clustering8Measure(gt,label)  %clustering result measurement



