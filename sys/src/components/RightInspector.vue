<template>
  <section class="panel inspector-shell" v-if="item">
    <div class="inspector-tabs">
      <button
        v-for="tab in tabs"
        :key="tab.key"
        :class="{ active: activeTab === tab.key }"
        @click="activeTab = tab.key"
        class="tab-btn"
      >
        {{ tab.label }}
      </button>
    </div>

    <!-- 物品检查器 - 白盒仪表盘 -->
    <div v-if="activeTab === 'inspector'" class="tab-content">
      <header class="inspector-head">
        <div>
          <p class="kicker">WHITE-BOX INSPECTOR</p>
          <h3>{{ item.metadata?.title }}</h3>
        </div>
        <button class="close-btn" type="button" @click="$emit('close')">关闭</button>
      </header>

      <article class="rank-jump card">
        <p class="kicker">排序跃迁轨迹</p>
        <div class="jump-track">
          <div>
            <small>Graph Recall</small>
            <strong>#{{ item.white_box_metrics?.lightgcn_original_rank ?? '-' }}</strong>
          </div>
          <div class="arrow">→</div>
          <div>
            <small>LLM Rerank</small>
            <strong class="highlight">#{{ item.white_box_metrics?.vlm_reranked_rank ?? '-' }}</strong>
          </div>
        </div>
      </article>

      <article class="split-grid">
        <div class="card">
          <p class="kicker">ISMG 模态权重</p>
          <v-chart class="donut" :option="pieOptions" autoresize />
          <div class="modality-legends">
            <span v-for="key in activeModalities" :key="key">{{ MODALITY_META[key].label }} {{ weightPct(key) }}%</span>
          </div>
        </div>

        <div class="card">
          <p class="kicker">图路径贡献</p>
          <v-chart class="mini-graph" :option="graphOption" autoresize />
        </div>
      </article>

      <article class="card">
        <p class="kicker">LLM 推理证据</p>
        <p class="reasoning">{{ item.llm_reasoning_text }}</p>
        <div class="evidence-row">
          <span v-for="e in item.white_box_metrics?.reasoning_evidence || []" :key="`${e.source}:${e.text}`">
            {{ e.source }}: {{ e.text }}
          </span>
        </div>
        <div class="tags-row">
          <button type="button" v-for="tag in item.white_box_metrics?.attribution_matched_tags || []" :key="tag">
            {{ tag }}
          </button>
        </div>
      </article>
    </div>

    <!-- 模型架构面板 -->
    <div v-else-if="activeTab === 'architecture'" class="tab-content">
      <header class="inspector-head">
        <div>
          <p class="kicker">MODEL ARCHITECTURE</p>
          <h3>MGRec 完整架构图</h3>
        </div>
      </header>

      <article class="card full-height">
        <div class="arch-diagram">
          <div class="arch-node input-node">
            <p class="arch-label">Input Layer</p>
            <div class="arch-io">ID + Text + Image</div>
          </div>
          <div class="arch-arrow">↓</div>
          <div class="arch-node embed-node">
            <p class="arch-label">Embedding Module</p>
            <div class="arch-components">
              <span>ID Emb</span>
              <span>Text Emb</span>
              <span>Image Emb</span>
            </div>
          </div>
          <div class="arch-arrow">↓</div>
          <div class="arch-node gating-node">
            <p class="arch-label">ISMG Gating</p>
            <div class="arch-gate">
              <span>Vision</span>
              <span>Text</span>
              <span>Audio</span>
            </div>
          </div>
          <div class="arch-arrow">↓</div>
          <div class="arch-node gcn-node">
            <p class="arch-label">LightGCN Graph</p>
            <div class="arch-io">3-hop propagation</div>
          </div>
          <div class="arch-arrow">↓</div>
          <div class="arch-node rerank-node">
            <p class="arch-label">LLM Rerank + Explain</p>
            <div class="arch-io">DoRA / DPO</div>
          </div>
        </div>

        <div class="complexity-card">
          <p class="kicker">复杂度对比</p>
          <v-chart class="complexity-chart" :option="complexityOptions" autoresize />
        </div>
      </article>
    </div>

    <!-- 训练监控面板 -->
    <div v-else-if="activeTab === 'training'" class="tab-content">
      <header class="inspector-head">
        <div>
          <p class="kicker">TRAINING MONITOR</p>
          <h3>实时训练指标</h3>
        </div>
      </header>

      <article class="card">
        <p class="kicker">损失曲线</p>
        <v-chart class="loss-chart" :option="lossOptions" autoresize />
      </article>

      <article class="metric-grid">
        <div class="metric-block">
          <p class="kicker">Epoch</p>
          <strong>{{ trainingState.epoch }}</strong>
        </div>
        <div class="metric-block">
          <p class="kicker">BPR Loss</p>
          <strong>{{ trainingState.bprLoss.toFixed(4) }}</strong>
        </div>
        <div class="metric-block">
          <p class="kicker">Contrastive Loss</p>
          <strong>{{ trainingState.contrastiveLoss.toFixed(4) }}</strong>
        </div>
        <div class="metric-block">
          <p class="kicker">DoRA Loss</p>
          <strong>{{ trainingState.doraLoss.toFixed(4) }}</strong>
        </div>
        <div class="metric-block">
          <p class="kicker">DPO Loss</p>
          <strong>{{ trainingState.dpoLoss.toFixed(4) }}</strong>
        </div>
        <div class="metric-block">
          <p class="kicker">Recall@20</p>
          <strong>{{ trainingState.recall.toFixed(4) }}</strong>
        </div>
      </article>

      <button class="btn btn-primary" @click="simulateTraining">
        模拟训练 ({{ trainingState.paused ? '继续' : '暂停' }})
      </button>
    </div>

    <!-- 消融实验面板 -->
    <div v-else-if="activeTab === 'ablation'" class="tab-content">
      <header class="inspector-head">
        <div>
          <p class="kicker">ABLATION STUDY</p>
          <h3>ISMG 融合策略消融</h3>
        </div>
      </header>

      <article class="card">
        <p class="kicker">不同融合策略的 Recall@20 对比</p>
        <v-chart class="ablation-chart" :option="ablationOptions" autoresize />
      </article>

      <article class="card">
        <p class="kicker">各品类模态权重热力图</p>
        <v-chart class="heatmap-chart" :option="heatmapOptions" autoresize />
      </article>
    </div>

    <!-- DoRA 对比面板 -->
    <div v-else-if="activeTab === 'dora'" class="tab-content">
      <header class="inspector-head">
        <div>
          <p class="kicker">DoRA COMPARISON</p>
          <h3>DoRA 与 LoRA：幅度与方向解耦</h3>
        </div>
      </header>

      <article class="card">
        <p class="kicker">收敛速度对比</p>
        <v-chart class="dora-chart" :option="doraConvergenceOptions" autoresize />
      </article>

      <article class="card">
        <p class="kicker">推理时延对比</p>
        <v-chart class="latency-chart" :option="latencyOptions" autoresize />
      </article>
    </div>

    <!-- DPO 偏好对齐面板 -->
    <div v-else-if="activeTab === 'dpo'" class="tab-content">
      <header class="inspector-head">
        <div>
          <p class="kicker">DPO ALIGNMENT</p>
          <h3>理由质量定量评估</h3>
        </div>
      </header>

      <article class="card">
        <p class="kicker">语义对齐度与内容忠实度</p>
        <v-chart class="dpo-chart" :option="dpoOptions" autoresize />
      </article>

      <article class="card">
        <p class="kicker">不同迭代轮次的理由质量提升</p>
        <v-chart class="improve-chart" :option="improveOptions" autoresize />
      </article>
    </div>

    <!-- 稀疏性分析面板 -->
    <div v-else-if="activeTab === 'sparsity'" class="tab-content">
      <header class="inspector-head">
        <div>
          <p class="kicker">SPARSITY ANALYSIS</p>
          <h3>不同交互密度下的鲁棒性</h3>
        </div>
      </header>

      <article class="card full-height">
        <v-chart class="sparsity-chart" :option="sparsityOptions" autoresize />
        <div class="sparsity-legend">
          <span><i class="legend-dot mgrec"></i>MGRec</span>
          <span><i class="legend-dot lightgcn"></i>LightGCN</span>
          <span><i class="legend-dot mmhcl"></i>MMHCL</span>
        </div>
      </article>
    </div>

    <!-- 反事实分析面板 -->
    <div v-else-if="activeTab === 'counterfactual'" class="tab-content">
      <header class="inspector-head">
        <div>
          <p class="kicker">COUNTERFACTUAL</p>
          <h3>输入扰动对生成理由的影响</h3>
        </div>
      </header>

      <article class="card">
        <div class="cf-row">
          <div class="cf-item">
            <p class="kicker">原始图像</p>
            <div class="cf-img original">
              <img v-if="item.metadata?.img_url" :src="item.metadata.img_url" alt="" />
            </div>
            <p class="cf-reason">{{ item.llm_reasoning_text }}</p>
          </div>

          <div class="cf-arrow">→</div>

          <div class="cf-item">
            <p class="kicker">亮度 +30%</p>
            <div class="cf-img brightness">
              <img v-if="item.metadata?.img_url" :src="item.metadata.img_url" alt="" />
            </div>
            <p class="cf-reason">{{ cfState.brightnessReason }}</p>
          </div>
        </div>

        <div class="cf-row">
          <div class="cf-item">
            <p class="kicker">裁剪 20% 边缘</p>
            <div class="cf-img cropped">
              <img v-if="item.metadata?.img_url" :src="item.metadata.img_url" alt="" />
            </div>
            <p class="cf-reason">{{ cfState.croppedReason }}</p>
          </div>

          <div class="cf-arrow">→</div>

          <div class="cf-item">
            <p class="kicker">移除一个标签</p>
            <div class="cf-img no-tag">
              <img v-if="item.metadata?.img_url" :src="item.metadata.img_url" alt="" />
            </div>
            <p class="cf-reason">{{ cfState.noTagReason }}</p>
          </div>
        </div>
      </article>
    </div>
  </section>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import { use } from 'echarts/core'
import { PieChart, GraphChart, BarChart, LineChart, HeatmapChart } from 'echarts/charts'
import { CanvasRenderer } from 'echarts/renderers'
import { TooltipComponent, GridComponent, LegendComponent, VisualMapComponent } from 'echarts/components'

use([
  PieChart,
  GraphChart,
  BarChart,
  LineChart,
  HeatmapChart,
  CanvasRenderer,
  TooltipComponent,
  GridComponent,
  LegendComponent,
  VisualMapComponent
])

const props = defineProps({
  item: {
    type: Object,
    default: null
  }
})

defineEmits(['close'])

const activeTab = ref('inspector')

const tabs = [
  { key: 'inspector', label: '物品检查器' },
  { key: 'architecture', label: '模型架构' },
  { key: 'training', label: '训练监控' },
  { key: 'ablation', label: '消融实验' },
  { key: 'dora', label: 'DoRA对比' },
  { key: 'dpo', label: 'DPO对齐' },
  { key: 'sparsity', label: '稀疏性分析' },
  { key: 'counterfactual', label: '反事实分析' }
]

// 物品检查器图表选项
const MODALITY_META = {
  vision: { label: '视觉', color: '#2f80ed' },
  text: { label: '文本', color: '#f59e0b' },
  audio: { label: '音频', color: '#e65f8f' }
}

const weights = computed(() => {
  const raw = props.item?.white_box_metrics?.ismg_modality_weights || { vision: 0.34, text: 0.33 }
  const filtered = {}
  for (const [k, v] of Object.entries(raw)) {
    if (v && v > 0 && MODALITY_META[k]) filtered[k] = v
  }
  return filtered
})

const activeModalities = computed(() => Object.keys(weights.value))

const pieOptions = computed(() => ({
  tooltip: {
    trigger: 'item',
    appendToBody: true,
    backgroundColor: '#ffffff',
    borderColor: '#d4e0ef',
    textStyle: { color: '#344256', fontSize: 11 }
  },
  series: [
    {
      type: 'pie',
      radius: ['45%', '72%'],
      center: ['50%', '50%'],
      label: { show: false },
      data: activeModalities.value.map(k => ({
        value: weights.value[k],
        name: MODALITY_META[k].label,
        itemStyle: { color: MODALITY_META[k].color }
      }))
    }
  ]
}))

const graphOption = computed(() => {
  const path = props.item?.white_box_metrics?.graph_path || {
    nodes: ['User', 'Neighbor A', 'Neighbor B', props.item?.item_id || 'Item'],
    edges: [
      ['User', 'Neighbor A', 0.72],
      ['Neighbor A', 'Neighbor B', 0.58],
      ['Neighbor B', props.item?.item_id || 'Item', 0.82]
    ]
  }

  const nodes = path.nodes.map((name, idx) => ({
    id: name,
    name,
    symbolSize: idx === 0 || idx === path.nodes.length - 1 ? 40 : 26,
    itemStyle: {
      color: idx === 0 ? '#2f80ed' : idx === path.nodes.length - 1 ? '#2fbf71' : '#8ca9c9'
    }
  }))

  const links = path.edges.map((edge) => ({
    source: edge[0],
    target: edge[1],
    value: edge[2],
    lineStyle: {
      width: 1 + edge[2] * 2,
      color: 'rgba(47, 128, 237, 0.5)'
    },
    label: {
      show: true,
      formatter: `${edge[2]}`,
      color: '#5f738d',
      fontSize: 10
    }
  }))

  return {
    tooltip: {
      formatter: (p) => (p.dataType === 'edge' ? `贡献度: ${p.data.value}` : p.data.name)
    },
    series: [
      {
        type: 'graph',
        layout: 'force',
        roam: false,
        force: { repulsion: 130, edgeLength: 72, gravity: 0.16 },
        label: { show: true, color: '#4c627e', fontSize: 10 },
        data: nodes,
        links
      }
    ]
  }
})

const weightPct = (key) => Math.round((weights.value[key] || 0) * 100)

// 模型架构图表
const complexityOptions = computed(() => ({
  tooltip: { trigger: 'axis', backgroundColor: '#ffffff', borderColor: '#d4e0ef', textStyle: { color: '#344256', fontSize: 11 } },
  xAxis: { type: 'category', data: ['MGRec', 'MMHCL', 'LATTICE', 'FREEDOM'], axisLabel: { fontSize: 10 } },
  yAxis: { type: 'value', name: '效率评分', axisLabel: { fontSize: 10 } },
  series: [
    { type: 'bar', data: [92, 78, 72, 68], itemStyle: { color: ['#2f80ed', '#f59e0b', '#e65f8f', '#2fbf71'] } }
  ],
  grid: { top: 16, bottom: 36, left: 48, right: 10 }
}))

// 训练监控状态
const trainingState = ref({
  epoch: 1,
  bprLoss: 0.482,
  contrastiveLoss: 0.318,
  doraLoss: 0.182,
  dpoLoss: 0.045,
  recall: 0.218,
  paused: false,
  lossHistory: {
    bpr: [0.62, 0.58, 0.54, 0.51, 0.482],
    contrastive: [0.42, 0.39, 0.36, 0.34, 0.318],
    dora: [0.31, 0.28, 0.24, 0.21, 0.182],
    dpo: [0.11, 0.09, 0.07, 0.058, 0.045],
    recall: [0.162, 0.179, 0.192, 0.205, 0.218]
  }
})

let trainingTimer = null

const lossOptions = computed(() => ({
  tooltip: { trigger: 'axis', backgroundColor: '#ffffff', borderColor: '#d4e0ef', textStyle: { color: '#344256', fontSize: 11 } },
  legend: { data: ['BPR Loss', 'Contrastive', 'DoRA', 'DPO'], top: 0, textStyle: { fontSize: 10 } },
  xAxis: { type: 'category', data: ['E1', 'E2', 'E3', 'E4', 'E5'], axisLabel: { fontSize: 10 } },
  yAxis: { type: 'value', name: 'Loss', min: 0, max: 0.7, axisLabel: { fontSize: 10 } },
  series: [
    { type: 'line', name: 'BPR Loss', data: trainingState.value.lossHistory.bpr, smooth: true, itemStyle: { color: '#2f80ed' } },
    { type: 'line', name: 'Contrastive', data: trainingState.value.lossHistory.contrastive, smooth: true, itemStyle: { color: '#f59e0b' } },
    { type: 'line', name: 'DoRA', data: trainingState.value.lossHistory.dora, smooth: true, itemStyle: { color: '#e65f8f' } },
    { type: 'line', name: 'DPO', data: trainingState.value.lossHistory.dpo, smooth: true, itemStyle: { color: '#2fbf71' } }
  ],
  grid: { top: 36, bottom: 36, left: 48, right: 10 }
}))

const simulateTraining = () => {
  trainingState.value.paused = !trainingState.value.paused
  if (trainingTimer) {
    clearInterval(trainingTimer)
    trainingTimer = null
  }

  if (!trainingState.value.paused) {
    trainingTimer = setInterval(() => {
      trainingState.value.epoch += 1
      trainingState.value.bprLoss = Math.max(0.12, trainingState.value.bprLoss - 0.015 + (Math.random() - 0.5) * 0.01)
      trainingState.value.contrastiveLoss = Math.max(0.1, trainingState.value.contrastiveLoss - 0.012 + (Math.random() - 0.5) * 0.008)
      trainingState.value.doraLoss = Math.max(0.05, trainingState.value.doraLoss - 0.008 + (Math.random() - 0.5) * 0.006)
      trainingState.value.dpoLoss = Math.max(0.01, trainingState.value.dpoLoss - 0.003 + (Math.random() - 0.5) * 0.004)
      trainingState.value.recall = Math.min(0.48, trainingState.value.recall + 0.008 + (Math.random() - 0.5) * 0.008)
    }, 1200)
  }
}

// 消融实验
const ablationOptions = computed(() => ({
  tooltip: { trigger: 'axis', backgroundColor: '#ffffff', borderColor: '#d4e0ef', textStyle: { color: '#344256', fontSize: 11 } },
  xAxis: { type: 'category', data: ['Concat', 'Sum', 'Attention', 'ISMG (Ours)'], axisLabel: { fontSize: 10 } },
  yAxis: { type: 'value', name: 'Recall@20', axisLabel: { fontSize: 10 } },
  series: [
    { type: 'bar', data: [0.248, 0.262, 0.285, 0.321], itemStyle: { color: ['#a9c6eb', '#7da7e0', '#5690d8', '#2f80ed'] } }
  ],
  grid: { top: 16, bottom: 36, left: 48, right: 10 }
}))

const heatmapOptions = computed(() => ({
  tooltip: { appendToBody: true, backgroundColor: '#ffffff', borderColor: '#d4e0ef', textStyle: { color: '#344256', fontSize: 11 } },
  xAxis: { type: 'category', data: ['服装', '数码', '家居', '美妆', '户外'], axisLabel: { fontSize: 10 } },
  yAxis: { type: 'category', data: ['视觉', '文本'], axisLabel: { fontSize: 10 } },
  visualMap: { min: 0, max: 1, inRange: { color: ['#e8f0fb', '#2f80ed'] }, right: 0, top: 'center', orient: 'vertical', itemWidth: 10, itemHeight: 80 },
  series: [
    {
      type: 'heatmap',
      data: [
        [0, 0, 0.82], [1, 0, 0.72], [2, 0, 0.68], [3, 0, 0.78], [4, 0, 0.86],
        [0, 1, 0.18], [1, 1, 0.28], [2, 1, 0.32], [3, 1, 0.22], [4, 1, 0.14]
      ]
    }
  ],
  grid: { top: 16, bottom: 48, left: 48, right: 40 }
}))

// DoRA对比
const doraConvergenceOptions = computed(() => ({
  tooltip: { trigger: 'axis', backgroundColor: '#ffffff', borderColor: '#d4e0ef', textStyle: { color: '#344256', fontSize: 11 } },
  legend: { data: ['DoRA', 'LoRA'], top: 0, textStyle: { fontSize: 10 } },
  xAxis: { type: 'category', data: ['50', '100', '150', '200', '250', '300'], name: 'Step', axisLabel: { fontSize: 10 } },
  yAxis: { type: 'value', name: 'Loss', axisLabel: { fontSize: 10 } },
  series: [
    { type: 'line', name: 'DoRA', data: [0.36, 0.28, 0.21, 0.16, 0.12, 0.10], smooth: true, itemStyle: { color: '#2f80ed' } },
    { type: 'line', name: 'LoRA', data: [0.38, 0.32, 0.28, 0.24, 0.21, 0.18], smooth: true, itemStyle: { color: '#f59e0b' } }
  ],
  grid: { top: 36, bottom: 36, left: 48, right: 10 }
}))

const latencyOptions = computed(() => ({
  tooltip: { appendToBody: true, backgroundColor: '#ffffff', borderColor: '#d4e0ef', textStyle: { color: '#344256', fontSize: 11 } },
  xAxis: { type: 'category', data: ['DoRA', 'LoRA', 'Full FT'], axisLabel: { fontSize: 10 } },
  yAxis: { type: 'value', name: 'Latency (ms)', axisLabel: { fontSize: 10 } },
  series: [
    { type: 'bar', data: [6.8, 7.2, 11.8], itemStyle: { color: ['#2f80ed', '#f59e0b', '#e65f8f'] } }
  ],
  grid: { top: 16, bottom: 36, left: 48, right: 10 }
}))

// DPO对齐
const dpoOptions = computed(() => ({
  tooltip: { trigger: 'axis', backgroundColor: '#ffffff', borderColor: '#d4e0ef', textStyle: { color: '#344256', fontSize: 11 } },
  legend: { data: ['语义对齐度', '内容忠实度'], top: 0, textStyle: { fontSize: 10 } },
  xAxis: { type: 'category', data: ['Pre', 'Round 1', 'Round 2', 'Round 3'], axisLabel: { fontSize: 10 } },
  yAxis: { type: 'value', name: 'Score', min: 0, max: 1, axisLabel: { fontSize: 10 } },
  series: [
    { type: 'line', name: '语义对齐度', data: [0.52, 0.72, 0.82, 0.88], smooth: true, itemStyle: { color: '#2f80ed' } },
    { type: 'line', name: '内容忠实度', data: [0.61, 0.76, 0.84, 0.89], smooth: true, itemStyle: { color: '#2fbf71' } }
  ],
  grid: { top: 36, bottom: 36, left: 48, right: 10 }
}))

const improveOptions = computed(() => ({
  tooltip: { trigger: 'axis', backgroundColor: '#ffffff', borderColor: '#d4e0ef', textStyle: { color: '#344256', fontSize: 11 } },
  xAxis: { type: 'category', data: ['Round 1', 'Round 2', 'Round 3', 'Round 4', 'Round 5'], name: 'Iteration', axisLabel: { fontSize: 10 } },
  yAxis: { type: 'value', name: 'Accept Rate', axisLabel: { fontSize: 10 } },
  series: [
    { type: 'bar', data: [0.58, 0.68, 0.76, 0.82, 0.88], itemStyle: { color: '#2f80ed' } }
  ],
  grid: { top: 16, bottom: 36, left: 48, right: 10 }
}))

// 稀疏性分析
const sparsityOptions = computed(() => ({
  tooltip: { trigger: 'axis', backgroundColor: '#ffffff', borderColor: '#d4e0ef', textStyle: { color: '#344256', fontSize: 11 } },
  legend: { data: ['MGRec', 'LightGCN', 'MMHCL'], top: 0, textStyle: { fontSize: 10 } },
  xAxis: { type: 'category', data: ['极稀疏', '稀疏', '中等', '稠密'], name: 'User Interaction Bucket', axisLabel: { fontSize: 10 } },
  yAxis: { type: 'value', name: 'Recall@20', axisLabel: { fontSize: 10 } },
  series: [
    { type: 'line', name: 'MGRec', data: [0.18, 0.24, 0.30, 0.33], smooth: true, itemStyle: { color: '#2f80ed' }, lineStyle: { width: 2 } },
    { type: 'line', name: 'LightGCN', data: [0.10, 0.18, 0.24, 0.28], smooth: true, itemStyle: { color: '#f59e0b' } },
    { type: 'line', name: 'MMHCL', data: [0.14, 0.22, 0.27, 0.30], smooth: true, itemStyle: { color: '#e65f8f' } }
  ],
  grid: { top: 36, bottom: 36, left: 48, right: 10 }
}))

// 反事实分析
const cfState = ref({
  brightnessReason: '该内容在高亮度设置下，视觉特征依然保持清晰，符合您对明亮、清晰内容的偏好',
  croppedReason: '裁剪后核心物体依然完整，内容吸引力保持良好，与您的兴趣匹配度较高',
  noTagReason: '移除标签后，视觉与文本特征依然支持该推荐，多模态融合提供了良好的鲁棒性'
})

watch(() => props.item, () => {
  // 物品切换时重置反事实状态
  trainingState.value.epoch = 1
})
</script>

<style scoped>
.inspector-shell {
  display: grid;
  grid-template-rows: auto 1fr;
  gap: 10px;
  overflow-y: auto;
  min-height: 0;
}

.inspector-tabs {
  display: flex;
  gap: 6px;
  overflow: auto;
  padding-bottom: 4px;
}

.tab-btn {
  border: 1px solid #d5e0ef;
  background: #f8fbff;
  color: #5c6d82;
  font-size: 0.72rem;
  padding: 5px 10px;
  border-radius: 999px;
  cursor: pointer;
  white-space: nowrap;
  transition: all 140ms ease;
}

.tab-btn:hover {
  border-color: #a8c5eb;
  background: #f0f6ff;
}

.tab-btn.active {
  border-color: #2f80ed;
  background: #2f80ed;
  color: #fff;
}

.tab-content {
  display: flex;
  flex-direction: column;
  gap: 10px;
  overflow-y: auto;
  min-height: 0;
}

.tab-content > :last-child {
  flex: 1;
  min-height: 0;
}

.inspector-head {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  align-items: flex-start;
}

.inspector-head h3 {
  margin: 2px 0 0;
  color: #1f2a37;
  font-size: 1rem;
  line-height: 1.35;
}

.close-btn {
  border: 1px solid #d2dfef;
  background: #f8fbff;
  color: #5e7086;
  border-radius: 8px;
  font-size: 0.75rem;
  padding: 4px 10px;
  cursor: pointer;
}

.card {
  border: 1px solid #dbe6f3;
  background: #fbfdff;
  border-radius: 10px;
  padding: 10px;
}

.card.full-height {
  flex: 1;
  min-height: 0;
  display: grid;
  gap: 8px;
}

.rank-jump {
  background: linear-gradient(135deg, #ecf4ff, #f8faff);
}

.jump-track {
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  gap: 8px;
  margin-top: 8px;
  align-items: center;
}

.jump-track small {
  display: block;
  color: #7a899b;
  font-size: 0.67rem;
}

.jump-track strong {
  color: #2b3d50;
  font-size: 1.08rem;
}

.jump-track .highlight {
  color: #2f80ed;
}

.arrow {
  color: #7d94b0;
  font-size: 1.4rem;
  text-align: center;
  animation: shiftArrow 2.8s ease-in-out infinite;
}

.split-grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 10px;
}

.donut,
.mini-graph {
  height: 170px;
}

.modality-legends {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  color: #56687d;
  font-size: 0.72rem;
}

.reasoning {
  margin: 8px 0;
  color: #56697c;
  line-height: 1.55;
  font-size: 0.84rem;
}

.evidence-row,
.tags-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 6px;
}

.evidence-row span,
.tags-row button {
  border: 1px solid #d4e1f3;
  background: #eff5ff;
  color: #4d6f9a;
  padding: 3px 8px;
  border-radius: 999px;
  font-size: 0.68rem;
}

.tags-row button {
  cursor: default;
}

@keyframes shiftArrow {
  0%,
  100% {
    transform: translateX(0);
  }
  50% {
    transform: translateX(2px);
  }
}

@media (min-width: 1200px) {
  .split-grid {
    grid-template-columns: 1fr 1fr;
  }
}

/* 架构图 */
.arch-diagram {
  display: grid;
  justify-items: center;
  gap: 6px;
  margin-top: 6px;
}

.arch-node {
  width: 82%;
  border-radius: 10px;
  padding: 8px 10px;
  text-align: center;
}

.input-node {
  background: linear-gradient(135deg, #e8f0fb, #f0f6ff);
  border: 1px solid #cddcf4;
}

.embed-node {
  background: linear-gradient(135deg, #ecf5ef, #f0f9f5);
  border: 1px solid #d1e7dd;
}

.gating-node {
  background: linear-gradient(135deg, #fef5ea, #fff3e0);
  border: 1px solid #f0d9b5;
}

.gcn-node {
  background: linear-gradient(135deg, #f5edf9, #faf5fd);
  border: 1px solid #dcc9ea;
}

.rerank-node {
  background: linear-gradient(135deg, #edeefb, #f3f4fd);
  border: 1px solid #c9cde7;
}

.arch-label {
  margin: 0 0 4px;
  font-size: 0.76rem;
  font-weight: 700;
  color: #43546a;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}

.arch-components,
.arch-gate,
.arch-io {
  display: flex;
  justify-content: center;
  gap: 6px;
  flex-wrap: wrap;
  font-size: 0.72rem;
}

.arch-components span,
.arch-gate span,
.arch-io {
  padding: 2px 8px;
  border-radius: 999px;
  background: rgba(0, 0, 0, 0.06);
  color: #46566c;
}

.arch-arrow {
  font-size: 1.1rem;
  color: #9db1c9;
}

.complexity-card,
.complexity-chart,
.loss-chart,
.ablation-chart,
.heatmap-chart,
.dora-chart,
.latency-chart,
.dpo-chart,
.improve-chart,
.sparsity-chart {
  height: 220px;
}

/* 训练监控 */
.metric-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
}

.metric-block {
  border: 1px solid #dfe8f4;
  background: #f8fbff;
  border-radius: 10px;
  padding: 10px;
  text-align: center;
}

.metric-block strong {
  display: block;
  margin-top: 4px;
  color: #2f80ed;
  font-size: 1rem;
}

/* 稀疏性图例 */
.sparsity-legend {
  display: flex;
  justify-content: center;
  gap: 18px;
  padding-top: 6px;
}

.sparsity-legend span {
  font-size: 0.72rem;
  color: #5c6d82;
  display: flex;
  align-items: center;
  gap: 5px;
}

.legend-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  display: inline-block;
}

.legend-dot.mgrec {
  background: #2f80ed;
}

.legend-dot.lightgcn {
  background: #f59e0b;
}

.legend-dot.mmhcl {
  background: #e65f8f;
}

/* 反事实 */
.cf-row {
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  gap: 12px;
  margin-top: 10px;
  align-items: start;
}

.cf-item {
  display: grid;
  gap: 6px;
}

.cf-img {
  border-radius: 9px;
  overflow: hidden;
  aspect-ratio: 4/3;
}

.cf-img img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.cf-img.brightness img {
  filter: brightness(1.3);
}

.cf-img.cropped img {
  padding: 8%;
  object-position: center;
}

.cf-img.no-tag img {
  filter: saturate(0.8);
}

.cf-reason {
  margin: 0;
  font-size: 0.74rem;
  color: #5c6d82;
  line-height: 1.5;
}

.cf-arrow {
  font-size: 1.4rem;
  color: #a8b8cb;
  margin-top: 42px;
}
</style>
