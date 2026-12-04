# 独立运行热方程与 Burgers 补实验
所有命令从仓库根目录执行。每条 submit 命令只提交一个作业，未使用 Slurm 数组或 afterok 依赖。每个训练批次使用一个 16 核作业，含至多四个训练任务，每个进程四线程。按账户资源可人工并行提交不同批次。不要重复提交同一批。没有累计核时停止条件。

| 命令示例 | 作用 |
|---|---|
| bash submit.sh heat smoke | 单独检查热方程的六个模型/优化器组合，每个只更新两步 |
| bash submit.sh burgers smoke | 单独检查 Burgers |
| bash submit.sh heat list | 显示本方程各部分的训练次数与全部批号，不提交作业 |
| bash submit.sh heat matched 0 | 只提交热方程共同学习率的第 0 批 |
| bash submit.sh burgers matched 0 | 只提交 Burgers 第 0 批 |
| bash status.sh | 最近一次提交的状态、日志实际路径和末尾输出 |
| bash status.sh 123456 | 指定本目录提交的作业号 |

若已有原训练环境，可在提交前 export REV_PY=/实际环境/bin/python。未指定时计算节点探测原虚拟环境及现有解释器，检查 torch.optim.Muon、DeepXDE 等；若缺少环境，该作业会输出原因。原 Linux 环境的版本记录在 requirements-linux.txt。

## 每道方程需要的训练批号
- matched：0–7，共 30 次；两道方程合计 60 次，每次 20000 步。
- tune：0–8，共 36 次；全部完成后单独运行 bash submit.sh heat select（或 burgers select），冻结 2×2 网格的选择。
- joint：先 select，再用 list 看实际批号，然后逐批提交。joint 与 matched 如有相同任务，共用检查点。
- raw：0–9，共 40 次，比较去归一化后的 Full 和 No-Flow，各使用两个优化器。
- gate：0–4，共 20 次，固定 Full 门控为 0.5。
- long：0–9，共 40 次，从头运行 40000 步完整调度。只有此项为 40000 步。
- 除 joint 外，matched、raw、gate、long 均可直接基于原论文冻结设置运行。调参与正式种子、数据处理及配对统计沿用原协议。

## 测试与结果
如需从头重跑，请使用单独的检出目录，并先移出其中归档的 `revision_runs` 和 `results_fresh_test_revision` 两个目录，避免把新运行写入发布归档。
热方程先在计算节点单独运行 bash submit.sh heat fresh，生成 1000 个新输入并评分原 90 份权重。Burgers 复用原测试集和逐种子表。每一项的全部训练批次完成后单独运行，例如 bash submit.sh heat score matched 或 bash submit.sh burgers score raw。score 目标可选 matched、joint、raw、gate、long。每份结果单独写到 revision_runs/heat 或 revision_runs/burgers 下的 evaluation_项目名.json。选择、范围和对照均在查看结果前固定，保留所有种子及发散记录。原始模型新测试结果在 results_fresh_test_revision/analysis。旧版结果目录与本包分开；本包内同一训练任务中断后用同一批号重提即可恢复。

提交历史在 logs/submitted.tsv，各批作业日志和训练进程日志都在 logs/。完整运行时间仍受分区时限、并行额度和队列影响。下载包不会启动服务器作业。
