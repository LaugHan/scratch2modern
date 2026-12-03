(function () {
  var C = [
    ["第一章 · 训练", [["1.01", "microgpt"], ["1.02", "PyTorch"], ["1.03", "Batch"], ["1.04", "GPU"], ["1.05", "Tokenizer"], ["1.06", "优化器"], ["1.07", "学习率调度"], ["1.08", "数值精度"], ["1.09", "工程加速"], ["1.10", "训练细节"], ["1.11", "回顾"], ["1.12", "全量训练"]]],
    ["第二章 · 模型结构", [["2.01", "放大"], ["2.02", "位置编码"], ["2.03", "归一化"], ["2.04", "MLP"], ["2.05", "注意力的 K、V"], ["2.06", "形状"], ["2.07", "MoE"], ["2.08", "局部与线性注意力"], ["2.09", "长上下文"], ["2.10", "多 token 预测"], ["2.11", "回顾"], ["2.12", "全量训练"]]],
    ["第三章 · Infra", [["3.01", "测量"], ["3.02", "显存账"], ["3.03", "融合 kernel"], ["3.04", "矩阵乘法"], ["3.05", "FlashAttention"], ["3.06", "低精度"], ["3.07", "数据并行"], ["3.08", "ZeRO 与 FSDP"], ["3.09", "张量并行"], ["3.10", "流水线并行"], ["3.11", "上下文并行"], ["3.12", "专家并行"], ["3.13", "大集群"], ["3.14", "推理（上）"], ["3.15", "推理（下）"], ["3.16", "回顾"]]]
  ];
  var a = document.getElementById('side'), cur = a.dataset.cur, sub = a.querySelector('.subs');
  var subs = sub ? sub.innerHTML : '';
  var h = '';
  C.forEach(function (c) {
    var mine = c[1].some(function (s) { return s[0] === cur; });
    if (!mine) { h += '<div class="ch other"><a href="' + c[1][0][0] + '.html">' + c[0] + '</a></div>'; return; }
    h += '<div class="ch"><a href="./#chapters">' + c[0] + '</a></div><ol>';
    c[1].forEach(function (s) {
      var n = s[0], t = '<span class="sn">' + n + '</span>' + s[1];
      if (n === cur) h += '<li><a class="cur" href="' + n + '.html">' + t + '</a><ol>' + subs + '</ol></li>';
      else h += '<li><a href="' + n + '.html">' + t + '</a></li>';
    });
    h += '</ol>';
  });
  a.innerHTML = h;
})();
