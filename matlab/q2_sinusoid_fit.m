%%
clc
clear
close all
%%
% 加载图像并转换为灰度图
image_path = 'data/q2/sample_mask.jpeg';  % binary fracture mask
img = imread(image_path);

%%
% 提取黑色像素的坐标 (像素值为0)
[rows, cols] = find(img == 0);

% 定义正弦函数
sine_function = @(x, R, P, beta, C) R * sin(2 * pi * x / P + beta) + C;

% 正弦函数拟合的初始猜测值：振幅、周期、相位偏移、中心线位置
initial_guess = [max(rows) - min(rows), 94.25, 0, mean(rows)];

% 使用非线性最小二乘法进行拟合
options = optimset('Display', 'off');  % 不显示拟合过程的输出
params = lsqcurvefit(sine_function, initial_guess, cols, rows, [], [], options);

% 绘制拟合结果
x_fit = linspace(min(cols), max(cols), 1000);
y_fit = sine_function(x_fit, params(1), params(2), params(3), params(4));

figure;
scatter(cols, rows, 1, 'k');  % 绘制原始数据
hold on;
plot(x_fit, y_fit, 'r', 'LineWidth', 2);  % 绘制拟合曲线
title('正弦曲线拟合');
xlabel('X');
ylabel('Y');
legend('数据', '拟合的正弦曲线');
hold off;

% 输出拟合的参数
fprintf('拟合的参数：\n');
fprintf('振幅 (R): %.4f\n', params(1));
fprintf('周期 (P): %.4f\n', params(2));
fprintf('相位偏移 (beta): %.4f\n', params(3));
fprintf('中心线位置 (C): %.4f\n', params(4));
