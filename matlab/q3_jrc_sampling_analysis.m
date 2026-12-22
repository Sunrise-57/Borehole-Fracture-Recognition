%# 本程序及代码是在人工智能工具辅助下完成的，人工智能工具名称：chatgpt，版本:o5，开发机构:openAI，版本颁布日期:2025年8月7日
function process_multiple_curve_images()
    % 主函数：处理多张曲线图像，每张图片都进行采样点数循环分析
    % 处理图片：1.png, 2.png, ..., 10.png

    % 设置图片路径和名称
    image_folder = "data/q3_curves/";  % 图片文件夹路径
    image_names = arrayfun(@(x) sprintf("%d.png", x), 1:10, 'UniformOutput', false);
   
    % 定义采样点数范围
    num_range = 10:10:70;  % [10, 20, 30, 40, 50, 60, 70]
    num_images = length(image_names);
    num_sampling_points = length(num_range);
   
    fprintf('\n=== 开始批量处理多张图片 ===\n');
    fprintf('将处理 %d 张图片，每张图片测试 %d 种采样点数\n', num_images, num_sampling_points);
   
    % 修复：使用更兼容的方法显示图片列表
    fprintf('图片列表: ');
    for i = 1:length(image_names)
        fprintf('%s', image_names{i});
        if i < length(image_names)
            fprintf(', ');
        end
    end
    fprintf('\n');
   
    fprintf('采样点数: %s\n', mat2str(num_range));
    fprintf('\n');
   
    % 初始化结果存储结构
    all_results = struct();
    all_results.image_names = image_names;
    all_results.num_range = num_range;
    all_results.jrc_values = zeros(num_images, num_sampling_points);
    all_results.area_values = zeros(num_images, num_sampling_points);
    all_results.processing_times = zeros(num_images, num_sampling_points);
    all_results.quality_metrics = zeros(num_images, num_sampling_points, 3); % [变异系数, 平均间距, 最大间距]
    all_results.success_flags = false(num_images, 1); % 标记每张图片是否处理成功
   
    % 循环处理每张图片
    for img_idx = 1:num_images
        image_name = image_names{img_idx};
        image_path = fullfile(image_folder, image_name);
       
        fprintf('\n========== 处理图片 %d/%d: %s ==========\n', img_idx, num_images, image_name);
       
        % 检查图片文件是否存在
        if ~exist(image_path, 'file')
            fprintf('警告：图片文件不存在，跳过处理: %s\n', image_path);
            continue;
        end
       
        try
            % 对当前图片进行采样点数循环
            [jrc_vals, area_vals, proc_times, qual_metrics] = process_single_image_with_sampling_loop(image_path, num_range, img_idx);
           
            % 存储结果
            all_results.jrc_values(img_idx, :) = jrc_vals;
            all_results.area_values(img_idx, :) = area_vals;
            all_results.processing_times(img_idx, :) = proc_times;
            all_results.quality_metrics(img_idx, :, :) = qual_metrics;
            all_results.success_flags(img_idx) = true;
           
            fprintf('图片 %s 处理完成！\n', image_name);
           
        catch ME
            fprintf('图片 %s 处理失败: %s\n', image_name, ME.message);
            all_results.success_flags(img_idx) = false;
        end
    end
   
    % 统计成功处理的图片数量
    successful_images = sum(all_results.success_flags);
    fprintf('\n=== 批量处理完成 ===\n');
    fprintf('成功处理: %d/%d 张图片\n', successful_images, num_images);
   
    if successful_images > 0
        % 显示汇总结果
        display_multi_image_summary(all_results);
       
        % 保存汇总结果
        save_multi_image_results(all_results);
       
        % 创建多图片对比分析图表
        create_multi_image_comparison_plots(all_results);
       
        % 创建单图片详细分析（仅对第一张成功处理的图片）
        create_detailed_analysis_for_first_image(all_results);
    else
        fprintf('没有图片处理成功，请检查图片路径和文件格式。\n');
    end
end

function [jrc_values, area_values, processing_times, quality_metrics] = process_single_image_with_sampling_loop(image_path, num_range, img_idx)
    % 对单张图片进行采样点数循环处理
    % 输入：image_path - 图片路径
    %       num_range - 采样点数范围
    %       img_idx - 图片索引
    % 输出：各采样点数对应的结果数组
   
    num_results = length(num_range);
    jrc_values = zeros(num_results, 1);
    area_values = zeros(num_results, 1);
    processing_times = zeros(num_results, 1);
    quality_metrics = zeros(num_results, 3);
   
    fprintf('开始处理采样点数循环...\n');
   
    % 循环处理不同采样点数
    for i = 1:num_results
        num = num_range(i);
        fprintf('  处理采样点数: %d\n', num);
       
        % 记录开始时间
        tic;
       
        try
            % 提取曲线和采样点
            [~, points] = extract_curve_from_grayscale(image_path, num);
           
            % 验证采样质量
            quality_info = verify_sampling_quality(points);
           
            % 计算JRC值
            jrc_value = calculate_JRC(points);
           
            % 计算面积值
            area_value = calculate_curve_area(points);
           
            % 记录处理时间
            processing_time = toc;
           
            % 存储结果
            jrc_values(i) = jrc_value;
            area_values(i) = area_value;
            processing_times(i) = processing_time;
            quality_metrics(i, :) = quality_info;
           
            fprintf('    JRC值: %.4f, 面积: %.2f, 时间: %.2fs\n', jrc_value, area_value, processing_time);
           
        catch ME
            fprintf('    采样点数 %d 处理失败: %s\n', num, ME.message);
            % 保持默认值（0）
        end
    end
   
    fprintf('采样点数循环处理完成。\n');
end

function display_multi_image_summary(all_results)
    % 显示多图片汇总结果
   
    fprintf('\n=== 多图片汇总结果 ===\n');
   
    % 获取成功处理的图片索引
    successful_idx = find(all_results.success_flags);
    num_successful = length(successful_idx);
   
    if num_successful == 0
        fprintf('没有成功处理的图片。\n');
        return;
    end
   
    % 显示每张图片的JRC值范围
    fprintf('\n各图片JRC值范围:\n');
    fprintf('%-12s %-15s %-15s %-15s %-15s\n', '图片名称', 'JRC最小值', 'JRC最大值', 'JRC平均值', 'JRC标准差');
    fprintf('%s\n', repmat('-', 1, 80));
   
    for i = 1:num_successful
        idx = successful_idx(i);
        jrc_vals = all_results.jrc_values(idx, :);
        jrc_vals = jrc_vals(jrc_vals ~= 0); % 去除失败的采样点数结果
       
        if ~isempty(jrc_vals)
            fprintf('%-12s %-15.4f %-15.4f %-15.4f %-15.4f\n', ...
                    all_results.image_names{idx}, min(jrc_vals), max(jrc_vals), ...
                    mean(jrc_vals), std(jrc_vals));
        end
    end
   
    % 显示各采样点数对应的平均JRC值
    fprintf('\n各采样点数对应的平均JRC值:\n');
    fprintf('%-12s %-15s %-15s %-15s\n', '采样点数', '平均JRC值', 'JRC标准差', '变异系数');
    fprintf('%s\n', repmat('-', 1, 60));
   
    for i = 1:length(all_results.num_range)
        num = all_results.num_range(i);
        jrc_col = all_results.jrc_values(successful_idx, i);
        jrc_col = jrc_col(jrc_col ~= 0); % 去除失败的结果
       
        if ~isempty(jrc_col)
            mean_jrc = mean(jrc_col);
            std_jrc = std(jrc_col);
            cv_jrc = std_jrc / mean_jrc;
            fprintf('%-12d %-15.4f %-15.4f %-15.4f\n', num, mean_jrc, std_jrc, cv_jrc);
        end
    end
   
    % 统计分析
    fprintf('\n=== 整体统计分析 ===\n');
    all_jrc_values = all_results.jrc_values(successful_idx, :);
    all_jrc_values = all_jrc_values(all_jrc_values ~= 0);
   
    if ~isempty(all_jrc_values)
        fprintf('所有JRC值范围: [%.4f, %.4f]\n', min(all_jrc_values), max(all_jrc_values));
        fprintf('所有JRC值平均值: %.4f\n', mean(all_jrc_values));
        fprintf('所有JRC值标准差: %.4f\n', std(all_jrc_values));
    end
   
    all_area_values = all_results.area_values(successful_idx, :);
    all_area_values = all_area_values(all_area_values ~= 0);
   
    if ~isempty(all_area_values)
        fprintf('所有面积值范围: [%.2f, %.2f] 平方像素\n', min(all_area_values), max(all_area_values));
        fprintf('所有面积值平均值: %.2f 平方像素\n', mean(all_area_values));
    end
end

function save_multi_image_results(all_results)
    % 保存多图片结果
   
    % 创建详细结果表格
    successful_idx = find(all_results.success_flags);
    num_successful = length(successful_idx);
   
    if num_successful == 0
        fprintf('没有成功处理的图片，无法保存结果。\n');
        return;
    end
   
    % 创建详细结果表格
    detailed_results = [];
    for img_idx = 1:num_successful
        idx = successful_idx(img_idx);
        image_name = all_results.image_names{idx};
       
        for i = 1:length(all_results.num_range)
            num = all_results.num_range(i);
            jrc_val = all_results.jrc_values(idx, i);
            area_val = all_results.area_values(idx, i);
           
            if jrc_val ~= 0  % 只保存成功的结果
                detailed_results = [detailed_results; ...
                    {image_name, num, jrc_val, area_val, ...
                     all_results.processing_times(idx, i), ...
                     all_results.quality_metrics(idx, i, 1), ...
                     all_results.quality_metrics(idx, i, 2), ...
                     all_results.quality_metrics(idx, i, 3)}];
            end
        end
    end
   
    % 转换为表格（如果支持table函数）
    try
        detailed_table = cell2table(detailed_results, ...
            'VariableNames', {'图片名称', '采样数', 'JRC值', '面积值', ...
                             '处理时间', '变异系数', '平均间距', '最大间距'});
       
        % 保存为Excel文件
        try
            writetable(detailed_table, 'multi_image_curve_analysis.xlsx');
            fprintf('Excel文件已保存: multi_image_curve_analysis.xlsx\n');
        catch
            fprintf('Excel文件保存失败，可能不支持writetable函数\n');
        end
    catch
        fprintf('表格转换失败，可能不支持table函数\n');
        detailed_table = [];
    end
   
    % 保存为MAT文件
    save('multi_image_curve_analysis.mat', 'all_results', 'detailed_results');
   
    % 保存为文本文件
    fid = fopen('multi_image_curve_analysis.txt', 'w');
    fprintf(fid, '多图片曲线分析结果\n');
    fprintf(fid, '==================\n');
    fprintf(fid, '生成时间: %s\n', datestr(now));
    fprintf(fid, '成功处理图片数: %d/%d\n\n', num_successful, length(all_results.image_names));
   
    % 写入详细结果
    fprintf(fid, '%-12s %-8s %-10s %-15s %-12s %-12s %-12s %-12s\n', ...
            '图片名称', '采样数', 'JRC值', '面积值(平方像素)', ...
            '处理时间(s)', '变异系数', '平均间距', '最大间距');
    fprintf(fid, '%s\n', repmat('-', 1, 120));
   
    for i = 1:size(detailed_results, 1)
        fprintf(fid, '%-12s %-8d %-10.4f %-15.2f %-12.2f %-12.6f %-12.6f %-12.6f\n', ...
                detailed_results{i, :});
    end
   
    fclose(fid);
   
    fprintf('结果已保存:\n');
    fprintf('  MAT文件: multi_image_curve_analysis.mat\n');
    fprintf('  文本文件: multi_image_curve_analysis.txt\n');
end

function create_multi_image_comparison_plots(all_results)
    % 创建多图片对比分析图表
   
    successful_idx = find(all_results.success_flags);
    if isempty(successful_idx)
        fprintf('没有成功处理的图片，无法创建对比图表。\n');
        return;
    end
   
    figure('Position', [50, 50, 1600, 1000]);
   
    % 子图1：每张图片的JRC值随采样数变化
    subplot(2, 3, 1);
    hold on;
    colors = lines(length(successful_idx));
    legend_entries = {};
   
    for i = 1:length(successful_idx)
        idx = successful_idx(i);
        jrc_vals = all_results.jrc_values(idx, :);
        valid_idx = jrc_vals ~= 0;
       
        if any(valid_idx)
            plot(all_results.num_range(valid_idx), jrc_vals(valid_idx), ...
                 'o-', 'Color', colors(i, :), 'LineWidth', 2, 'MarkerSize', 6);
            legend_entries{end+1} = all_results.image_names{idx};
        end
    end
   
    xlabel('采样点数');
    ylabel('JRC值');
    title('各图片JRC值 vs 采样点数');
    legend(legend_entries, 'Location', 'best', 'Interpreter', 'none');
    grid on;
   
    % 子图2：各采样点数的平均JRC值
    subplot(2, 3, 2);
    mean_jrc = zeros(size(all_results.num_range));
    std_jrc = zeros(size(all_results.num_range));
   
    for i = 1:length(all_results.num_range)
        jrc_col = all_results.jrc_values(successful_idx, i);
        jrc_col = jrc_col(jrc_col ~= 0);
        if ~isempty(jrc_col)
            mean_jrc(i) = mean(jrc_col);
            std_jrc(i) = std(jrc_col);
        end
    end
   
    errorbar(all_results.num_range, mean_jrc, std_jrc, 'bo-', 'LineWidth', 2, 'MarkerSize', 8);
    xlabel('采样点数');
    ylabel('平均JRC值');
    title('平均JRC值 vs 采样点数（含标准差）');
    grid on;
   
    % 子图3：JRC值分布箱线图
    subplot(2, 3, 3);
    jrc_data = [];
    group_labels = {};
   
    for i = 1:length(successful_idx)
        idx = successful_idx(i);
        jrc_vals = all_results.jrc_values(idx, :);
        jrc_vals = jrc_vals(jrc_vals ~= 0);
        if ~isempty(jrc_vals)
            jrc_data = [jrc_data; jrc_vals'];
            group_labels = [group_labels; repmat({all_results.image_names{idx}}, length(jrc_vals), 1)];
        end
    end
   
    if ~isempty(jrc_data)
        try
            boxplot(jrc_data, group_labels, 'LabelOrientation', 'inline');
            ylabel('JRC值');
            title('各图片JRC值分布');
            xtickangle(45);
        catch
            % 如果boxplot不支持某些参数，使用简化版本
            boxplot(jrc_data, group_labels);
            ylabel('JRC值');
            title('各图片JRC值分布');
        end
    end
   
    % 子图4：面积值对比
    subplot(2, 3, 4);
    hold on;
   
    for i = 1:length(successful_idx)
        idx = successful_idx(i);
        area_vals = all_results.area_values(idx, :);
        valid_idx = area_vals ~= 0;
       
        if any(valid_idx)
            plot(all_results.num_range(valid_idx), area_vals(valid_idx), ...
                 's-', 'Color', colors(i, :), 'LineWidth', 2, 'MarkerSize', 6);
        end
    end
   
    xlabel('采样点数');
    ylabel('面积值 (平方像素)');
    title('各图片面积值 vs 采样点数');
    legend(legend_entries, 'Location', 'best', 'Interpreter', 'none');
    grid on;
   
    % 子图5：变异系数对比
    subplot(2, 3, 5);
    hold on;
   
    for i = 1:length(successful_idx)
        idx = successful_idx(i);
        cv_vals = all_results.quality_metrics(idx, :, 1);
        valid_idx = cv_vals ~= 0;
       
        if any(valid_idx)
            plot(all_results.num_range(valid_idx), cv_vals(valid_idx), ...
                 '^-', 'Color', colors(i, :), 'LineWidth', 2, 'MarkerSize', 6);
        end
    end
   
    xlabel('采样点数');
    ylabel('变异系数');
    title('各图片采样质量 vs 采样点数');
    legend(legend_entries, 'Location', 'best', 'Interpreter', 'none');
    grid on;
   
    % 子图6：处理时间对比
    subplot(2, 3, 6);
    hold on;
   
    for i = 1:length(successful_idx)
        idx = successful_idx(i);
        time_vals = all_results.processing_times(idx, :);
        valid_idx = time_vals ~= 0;
       
        if any(valid_idx)
            plot(all_results.num_range(valid_idx), time_vals(valid_idx), ...
                 'd-', 'Color', colors(i, :), 'LineWidth', 2, 'MarkerSize', 6);
        end
    end
   
    xlabel('采样点数');
    ylabel('处理时间 (秒)');
    title('各图片处理时间 vs 采样点数');
    legend(legend_entries, 'Location', 'best', 'Interpreter', 'none');
    grid on;
   
    % 保存图表
    saveas(gcf, 'multi_image_comparison_analysis.png');
    saveas(gcf, 'multi_image_comparison_analysis.fig');
   
    fprintf('多图片对比图表已保存:\n');
    fprintf('  PNG文件: multi_image_comparison_analysis.png\n');
    fprintf('  FIG文件: multi_image_comparison_analysis.fig\n');
end

function create_detailed_analysis_for_first_image(all_results)
    % 为第一张成功处理的图片创建详细分析
   
    successful_idx = find(all_results.success_flags);
    if isempty(successful_idx)
        return;
    end
   
    first_idx = successful_idx(1);
    image_name = all_results.image_names{first_idx};
   
    fprintf('\n=== 为第一张图片 %s 创建详细分析 ===\n', image_name);
   
    % 创建详细分析图表
    figure('Position', [100, 100, 1400, 900]);
   
    % 子图1：JRC值随采样数变化（带数值标签）
    subplot(2, 3, 1);
    jrc_vals = all_results.jrc_values(first_idx, :);
    valid_idx = jrc_vals ~= 0;
   
    if any(valid_idx)
        plot(all_results.num_range(valid_idx), jrc_vals(valid_idx), 'bo-', 'LineWidth', 2, 'MarkerSize', 8);
       
        % 添加数值标签
        for i = 1:length(all_results.num_range)
            if valid_idx(i)
                text(all_results.num_range(i), jrc_vals(i), sprintf('%.3f', jrc_vals(i)), ...
                     'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
            end
        end
       
        xlabel('采样点数');
        ylabel('JRC值');
        title(sprintf('%s - JRC值 vs 采样点数', image_name));
        grid on;
    end
   
    % 子图2：面积值随采样数变化
    subplot(2, 3, 2);
    area_vals = all_results.area_values(first_idx, :);
    valid_idx = area_vals ~= 0;
   
    if any(valid_idx)
        plot(all_results.num_range(valid_idx), area_vals(valid_idx), 'ro-', 'LineWidth', 2, 'MarkerSize', 8);
        xlabel('采样点数');
        ylabel('面积值 (平方像素)');
        title(sprintf('%s - 面积值 vs 采样点数', image_name));
        grid on;
    end
   
    % 子图3：变异系数
    subplot(2, 3, 3);
    cv_vals = all_results.quality_metrics(first_idx, :, 1);
    valid_idx = cv_vals ~= 0;
   
    if any(valid_idx)
        plot(all_results.num_range(valid_idx), cv_vals(valid_idx), 'go-', 'LineWidth', 2, 'MarkerSize', 8);
        xlabel('采样点数');
        ylabel('变异系数');
        title(sprintf('%s - 采样质量 vs 采样点数', image_name));
        grid on;
    end
   
    % 子图4：处理时间
    subplot(2, 3, 4);
    time_vals = all_results.processing_times(first_idx, :);
    valid_idx = time_vals ~= 0;
   
    if any(valid_idx)
        plot(all_results.num_range(valid_idx), time_vals(valid_idx), 'mo-', 'LineWidth', 2, 'MarkerSize', 8);
        xlabel('采样点数');
        ylabel('处理时间 (秒)');
        title(sprintf('%s - 处理时间 vs 采样点数', image_name));
        grid on;
    end
   
    % 子图5：JRC值分布
    subplot(2, 3, 5);
    jrc_vals = all_results.jrc_values(first_idx, :);
    jrc_vals = jrc_vals(jrc_vals ~= 0);
   
    if ~isempty(jrc_vals)
        histogram(jrc_vals, 6, 'FaceColor', 'blue', 'FaceAlpha', 0.7);
        xlabel('JRC值');
        ylabel('频数');
        title(sprintf('%s - JRC值分布', image_name));
        grid on;
    end
   
    % 子图6：综合信息
    subplot(2, 3, 6);
    axis off;
   
    jrc_vals = all_results.jrc_values(first_idx, :);
    jrc_vals = jrc_vals(jrc_vals ~= 0);
    area_vals = all_results.area_values(first_idx, :);
    area_vals = area_vals(area_vals ~= 0);
   
    if ~isempty(jrc_vals)
        text(0.1, 0.9, sprintf('图片: %s', image_name), 'FontSize', 14, 'FontWeight', 'bold');
        text(0.1, 0.7, sprintf('JRC范围: [%.4f, %.4f]', min(jrc_vals), max(jrc_vals)), 'FontSize', 12);
        text(0.1, 0.5, sprintf('JRC平均: %.4f', mean(jrc_vals)), 'FontSize', 12);
        text(0.1, 0.3, sprintf('JRC标准差: %.4f', std(jrc_vals)), 'FontSize', 12);
       
        if ~isempty(area_vals)
            text(0.1, 0.1, sprintf('面积平均: %.2f', mean(area_vals)), 'FontSize', 12);
        end
    end
   
    % 保存详细分析图表
    saveas(gcf, sprintf('detailed_analysis_%s.png', strrep(image_name, '.png', '')));
    saveas(gcf, sprintf('detailed_analysis_%s.fig', strrep(image_name, '.png', '')));
   
    fprintf('详细分析图表已保存: detailed_analysis_%s.png\n', strrep(image_name, '.png', ''));
end

% 保持其他函数不变...
function [gray_image, sampled_points] = extract_curve_from_grayscale(image_path, num)
    % 从灰度图像中提取曲线并等距取指定数量的点
    % 输入：image_path - 图像文件路径
    %       num - 采样点数
    % 输出：gray_image - 灰度图像
    %       sampled_points - 等距采样的点坐标 [x, y]
   
    % 步骤1: 读取图像并确保为灰度图像
    original_image = imread(image_path);
   
    if ndims(original_image) == 3
        gray_image = rgb2gray(original_image);
    else
        gray_image = original_image;
    end
   
    % 步骤2: 增强图像对比度（可选）
    gray_image = imadjust(gray_image);
   
    % 步骤3: 使用边缘检测提取曲线
    edges = edge(gray_image, 'canny', [0.1 0.2], 1);
   
    % 步骤4: 提取最长的连通分量作为目标曲线
    [labeled_image, num_components] = bwlabel(edges, 8);
   
    if num_components == 0
        error('未检测到任何曲线边缘');
    end
   
    % 统计每个连通分量的像素数量
    component_stats = regionprops(labeled_image, 'Area', 'PixelList');
    areas = [component_stats.Area];
   
    % 选择最大的连通分量（最长的曲线）
    [max_area, max_idx] = max(areas);
    target_pixels = component_stats(max_idx).PixelList; % [x, y] 格式
   
    fprintf('检测到 %d 条曲线，选择最长的曲线（%d 个像素点）\n', num_components, max_area);
   
    % 步骤5: 对曲线点进行排序（确保连续顺序）
    ordered_points = order_curve_points(target_pixels);
   
    % 步骤6: 等距取指定数量的点
    sampled_points = equidistant_sampling(ordered_points, num);
end

function ordered_points = order_curve_points(points)
    % 对曲线点进行排序，使其保持连续顺序
    % 输入：points - 无序的点集 [x, y]
    % 输出：ordered_points - 有序的点集 [x, y]
   
    if size(points, 1) < 2
        ordered_points = points;
        return;
    end
   
    % 使用旅行商问题(TSP)的最近邻方法排序点
    num_points = size(points, 1);
    visited = false(num_points, 1);
    ordered_indices = zeros(num_points, 1);
   
    % 从第一个点开始
    current_idx = 1;
    visited(1) = true;
    ordered_indices(1) = 1;
   
    for i = 2:num_points
        % 找到距离当前点最近的非访问点
        current_point = points(current_idx, :);
        unvisited_indices = find(~visited);
       
        % 计算到所有未访问点的距离
        distances = sqrt(sum((points(unvisited_indices, :) - current_point).^2, 2));
       
        % 找到最近的点
        [~, min_idx] = min(distances);
        next_idx = unvisited_indices(min_idx);
       
        % 更新状态
        visited(next_idx) = true;
        ordered_indices(i) = next_idx;
        current_idx = next_idx;
    end
   
    ordered_points = points(ordered_indices, :);
end

function sampled_points = equidistant_sampling(ordered_points, num_points)
    % 等距采样函数
    % 输入：ordered_points - 有序的点集 [x, y]
    %       num_points - 目标采样点数
    % 输出：sampled_points - 等距采样的点坐标 [x, y]
   
    % 计算累积弦长
    dx = diff(ordered_points(:, 1));
    dy = diff(ordered_points(:, 2));
    segment_lengths = sqrt(dx.^2 + dy.^2);
    cumulative_length = [0; cumsum(segment_lengths)];
    total_length = cumulative_length(end);
   
    if total_length == 0
        error('曲线长度为0，无法进行等距采样');
    end
   
    % 在总长度上等距分布目标点数
    target_distances = linspace(0, total_length, num_points);
   
    % 线性插值得到等距点
    x_sampled = interp1(cumulative_length, ordered_points(:, 1), target_distances, 'linear', 'extrap');
    y_sampled = interp1(cumulative_length, ordered_points(:, 2), target_distances, 'linear', 'extrap');
   
    sampled_points = [x_sampled', y_sampled'];
   
    fprintf('等距采样完成：从 %d 个点中采样 %d 个等距点\n', size(ordered_points, 1), num_points);
    fprintf('曲线总长度: %.2f 像素\n', total_length);
end

function jrc_value = calculate_JRC(points)
    % 计算JRC值（节理粗糙度系数）
    % 输入：points - 等距采样点坐标 [x, y]，N×2矩阵
    % 输出：jrc_value - JRC值
   
    % 检查输入点数量
    if size(points, 1) < 2
        error('至少需要2个点才能计算JRC值');
    end
   
    % 提取x和y坐标
    x = points(:, 1);
    y = points(:, 2);
   
    % 计算相邻点之间的差分
    dx = diff(x);
    dy = diff(y);
   
    % 检查是否有零间距点
    zero_dx_indices = find(dx == 0);
    if ~isempty(zero_dx_indices)
        warning('发现 %d 个点的x坐标相同，将添加微小扰动以避免除零错误', length(zero_dx_indices));
        % 添加微小扰动
        x(zero_dx_indices + 1) = x(zero_dx_indices + 1) + 1e-10;
        dx = diff(x); % 重新计算差分
    end
   
    % 计算斜率 (dy/dx)
    slopes = dy ./ dx;
   
    % 计算Z2参数（均方根斜率）
    % Z2 = sqrt( (1/L) * ∫(dy/dx)² dx ) ≈ sqrt( (1/N) * Σ(dy/dx)² )
    N = length(slopes); % 斜率数量
    Z2 = sqrt((1/N) * sum(slopes.^2));
   
    % 计算JRC值：JRC = 51.85 * Z2^0.6 - 10.37
    jrc_value = 51.85 * (Z2^0.6) - 10.37;
end

function area_value = calculate_curve_area(points)
    % 计算曲线与x轴围成的面积（x轴以下部分按正值计算）
    % 输入：points - 等距采样点坐标 [x, y]，N×2矩阵
    % 输出：area_value - 面积值（平方像素）
   
    % 检查输入点数量
    if size(points, 1) < 2
        error('至少需要2个点才能计算面积');
    end
   
    % 提取x和y坐标
    x = points(:, 1);
    y = points(:, 2);
   
    % 确保x坐标是单调递增的
    [x_sorted, sort_idx] = sort(x);
    y_sorted = y(sort_idx);
   
    % 计算面积（使用梯形积分法）
    % 对于每个梯形：面积 = 0.5 * (y1 + y2) * (x2 - x1)
    % 由于x轴以下部分按正值计算，直接使用y的绝对值
    y_abs = abs(y_sorted);
   
    % 计算梯形面积
    dx = diff(x_sorted);
    y_avg = (y_abs(1:end-1) + y_abs(2:end)) / 2;
    trapezoid_areas = y_avg .* dx;
   
    % 总面积
    area_value = sum(trapezoid_areas);
end

function quality_info = verify_sampling_quality(sampled_points)
    % 验证等距采样质量（修改版，返回质量指标）
    % 输入：sampled_points - 采样点坐标 [x, y]
    % 输出：quality_info - [变异系数, 平均间距, 最大间距]
   
    % 计算相邻点间距
    dx = diff(sampled_points(:, 1));
    dy = diff(sampled_points(:, 2));
    distances = sqrt(dx.^2 + dy.^2);
   
    % 统计信息
    mean_dist = mean(distances);
    std_dist = std(distances);
    cv = std_dist / mean_dist; % 变异系数
   
    % 返回质量指标
    quality_info = [cv, mean_dist, max(distances)];
end
