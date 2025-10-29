function [Z,C,J,w,con,obj,iter] = SWLRR(X, Par, mu)

v = length(X);
n = size(X{1},2);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
iter = 2;
iterMax = Par.maxIter;

Z = zeros(n, n);
C = zeros(n, n);
J = zeros(n, n);
Y1 = zeros(n, n);
Y2 = zeros(n, n);

w = 1/v*ones(1,v);

con = zeros(1,iterMax);
obj = zeros(1,iterMax);
obj1 = zeros(1,iterMax);

Z_store = cell(1, iterMax+1);
Z_store{1} = Z;
C_store = cell(1, iterMax+1);
C_store{1} = C;
J_store = cell(1, iterMax+1);
J_store{1} = J;
w_store = cell(1, iterMax+1);
w_store{1} = w;

while  (iter<=(iterMax+1))
    M1_SUM = 0;
    distX_SUM = 0;
    for i = 1:v
         M = w(i)^(Par.gamma/2)*X{i};
         M1 = M'*M;
         distX = L2_distance_1(M,M);
         M1_SUM = M1_SUM + M1;
         distX_SUM = distX_SUM + distX;
    end
    %% UPDATE Z
    Z = (2*M1_SUM+2*mu*eye(n))\(2*M1_SUM+mu*C+mu*J-Y1-Y2);
    %% UPDATE C
    temp1 = Z + Y1/mu;
    C = max(0,temp1 - Par.lambda_1*distX_SUM/mu)+min(0,temp1 + Par.lambda_1*distX_SUM/mu);
%     C = C - diag(diag(C));
    %% UPDATE J
    temp2 = Z + Y2/mu;
    [U,sigma,V] = svd(temp2,'econ');
    sigma = diag(sigma);
    svp = length(find(sigma>Par.lambda_2/mu));
    if svp>=1
        sigma = sigma(1:svp)-Par.lambda_2/mu;
    else
        svp = 1;
        sigma = 0;
    end
    J = U(:,1:svp)*diag(sigma)*V(:,1:svp)';

    %% UPDATE W
    a = zeros(1,v);
    for i = 1:v
        A = X{i}-X{i}*Z;
        asum = norm(A,'fro')^2;
        S = (abs(C)+abs(C)')/2;
        D = diag(sum(S));
        L = D-S;
        T = X{i}*L*X{i}';
        a(i) = (asum + Par.lambda_1*2*trace(T))^(1/(Par.gamma-1));
    end
    c = sum(1./a);
    for i = 1:v
        w(i) = 1/(c*a(i));
    end
    %% UPDATE Y1 AND Y2
    Y1 = Y1 + mu*(Z-C);
    Y2 = Y2 + mu*(Z-J);
   
    mu = min(Par.rho*mu,1e8);
    
    Z_store{iter} = Z;
    C_store{iter} = C;
    J_store{iter} = J;
    w_store{iter} = w;
    Z_diff = norm(Z - Z_store{(iter-1)},inf);
    C_diff = norm(C - C_store{(iter-1)},inf);
    J_diff = norm(J - J_store{(iter-1)},inf);
    w_diff = norm(w - w_store{(iter-1)},inf);
    S1_diff = norm(C - Z,inf);
    S2_diff = norm(J - Z,inf);
    con(1, iter-1)= max([Z_diff,C_diff,J_diff,w_diff,S1_diff,S2_diff]);
    obj(1, iter-1)= obj_compute(Z,w,X,Par);
    if con(1, iter-1) <= Par.toler
        break
    end
    iter = iter+1;    
end

function [value] = obj_compute(Z,w,data,Par)
    u = length(data);
    Term1 = 0;
    dist_term = 0;
    for i = 1:u
       MM = data{i}-data{i}*Z;
       A1 = w(i)^(Par.gamma)*norm(MM,'fro')^2;
       A2 = (abs(Z)+abs(Z)')/2;
       D1 = diag(sum(A2));
       L1 = D1-A2;
       T1 = data{i}*L1*data{i}';
       Term1 = Term1 + A1;
       dist_term = dist_term + w(i)^(Par.gamma)*2*trace(T1);
    end
    Term2 = Par.lambda_1*dist_term;
    Term3 = Par.lambda_2*sum(svd(Z));    
    value = Term1+Term2+Term3;