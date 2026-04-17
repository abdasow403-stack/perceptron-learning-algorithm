
% Perceptron Learning Algorithm Implementation

% Initialize parameters
learning_rate = 1;
max_epochs = 100;

% Input data (x1, x2, bias)
X = [0 0 1;
     0 1 1;
     1 0 1;
     1 1 1];

% Target outputs
T = [0; 1; 1; 1];

% Initialize weights (w1, w2, w_bias)
W = [0.1; 1.2; 0.8];

% Training the perceptron
for epoch = 1:max_epochs
    total_error = 0;

    for i = 1:size(X, 1)
        % Calculate net input
        net = X(i, :) * W;

        % Activation function (step function)
        y = net >= 0;

        % Calculate error
        error = T(i) - y;
        total_error = total_error + abs(error);

        % Update weights
        W = W + learning_rate * error * X(i, :)';
    end

    % Display progress
    fprintf('Epoch %d, Total Error: %d\n', epoch, total_error);

    % Stop if no errors
    if total_error == 0
        break;
    end
end

% Display final weights
disp('Final weights:');
disp(['w1: ', num2str(W(1))]);
disp(['w2: ', num2str(W(2))]);
disp(['w_bias: ', num2str(W(3))]);

% Test the trained perceptron
disp('Testing perceptron:');
for i = 1:size(X, 1)
    net = X(i, :) * W;
    y = net >= 0;
    fprintf('Input: [%d %d], Output: %d, Target: %d\n', X(i,1), X(i,2), y, T(i));
end

% Create input and target data (same as your example)
inputs = [0 0; 0 1; 1 0; 1 1]';
targets = [0; 1; 1; 1]';

% Create a perceptron
net = perceptron;

% Configure the network with our data
net = configure(net, inputs, targets);

% Set initial weights properly
% Configure the network with our data
net = configure(net, inputs, targets);

% Set initial weights properly
% For a perceptron with 2 inputs and 1 neuron:
net.IW{1,1} = [0.1 1.2];  % Input weights (1x2 matrix)
net.b{1} = 0.8;            % Bias (scalar)

% Display initial weights
disp('Initial weights:');
disp(['w1: ', num2str(net.IW{1,1}(1))]);
disp(['w2: ', num2str(net.IW{1,1}(2))]);
disp(['bias: ', num2str(net.b{1})]);

% Train the network
net.trainParam.epochs = 100;
[net, tr] = train(net, inputs, targets);

% Test the network
outputs = net(inputs);

% Display results
disp(' ');
disp('Inputs     Targets     Outputs');
disp([inputs' targets' outputs']);

% Display final weights
disp(' ');
disp('Final weights:');
disp(['w1: ', num2str(net.IW{1,1}(1))]);
disp(['w2: ', num2str(net.IW{1,1}(2))]);
disp(['bias: ', num2str(net.b{1})]);
