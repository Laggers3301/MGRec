<template>
  <section class="panel persona-shell">
    <header class="panel-head">
      <div>
        <p class="panel-kicker">用户语义画像</p>
        <h2>{{ personaName }}</h2>
      </div>
      <span class="online-dot">ONLINE</span>
    </header>

    <div class="metric-strip">
      <article class="metric-card">
        <p>行为边数</p>
        <strong>{{ metrics.historyEdges }}</strong>
      </article>
      <article class="metric-card">
        <p>语义置信度</p>
        <strong>{{ (metrics.semanticConfidence * 100).toFixed(1) }}%</strong>
      </article>
      <article class="metric-card">
        <p>当前场景</p>
        <strong>{{ metrics.sceneHint }}</strong>
      </article>
    </div>

    <article class="profile-box">
      <p class="panel-kicker">LLM 画像摘要</p>
      <p>{{ profileText || '等待载入中...' }}</p>
    </article>

    <article class="recent-box">
      <p class="panel-kicker">最近点击记录</p>
      <div v-if="recentClicks.length" class="recent-list">
        <button v-for="x in recentClicks.slice(0, 5)" :key="x.item_id + x.title" type="button">{{ x.title }}</button>
      </div>
      <p v-else class="empty-text">暂无点击记录，点击中间推荐卡可模拟新增行为边。</p>
    </article>

    <article>
      <p class="panel-kicker">偏好标签云</p>
      <div class="tag-cloud">
        <button
          v-for="tag in cloudTags"
          :key="tag"
          class="tag-chip"
          type="button"
        >
          {{ tag }}
        </button>
      </div>
    </article>

    <article class="radar-wrap">
      <p class="panel-kicker">兴趣分布雷达图</p>
      <v-chart class="radar-chart" :option="radarOption" autoresize />
    </article>
  </section>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  userSession: {
    type: Object,
    default: () => ({})
  },
  profileText: {
    type: String,
    default: ''
  },
  personaPanel: {
    type: Object,
    default: () => ({})
  },
  sceneName: {
    type: String,
    default: 'MicroLens'
  },
  recentClicks: {
    type: Array,
    default: () => []
  }
})

const personaName = computed(() => props.personaPanel?.name || '未选择画像')

const cloudTags = computed(() => {
  const panelTags = props.personaPanel?.word_cloud || []
  const userTags = props.userSession?.tags || []
  const merged = [...userTags, ...panelTags]
  return merged.length ? merged.slice(0, 10) : ['科技', '效率', '探索']
})

const metrics = computed(() => {
  const interactionCount = props.userSession?.interaction_count || 0
  return {
    historyEdges: interactionCount,
    semanticConfidence: 0.68 + Math.min(interactionCount * 0.02, 0.22),
    sceneHint: props.sceneName
  }
})

const radarOption = computed(() => {
  const values = props.personaPanel?.interests || [70, 45, 55, 48, 60]
  return {
    animationDuration: 800,
    radar: {
      indicator: [
        { name: '科技', max: 100 },
        { name: '时尚', max: 100 },
        { name: '户外', max: 100 },
        { name: '家居', max: 100 },
        { name: '娱乐', max: 100 }
      ],
      splitArea: {
        areaStyle: {
          color: ['#ffffff', '#f8fbff']
        }
      },
      axisName: {
        color: '#64748b',
        fontSize: 11
      },
      axisLine: { lineStyle: { color: '#d6e3f3' } },
      splitLine: { lineStyle: { color: '#e4ecf7' } },
      center: ['50%', '52%'],
      radius: '68%'
    },
    series: [
      {
        type: 'radar',
        data: [
          {
            value: values,
            symbol: 'circle',
            symbolSize: 5,
            lineStyle: { width: 2, color: '#2f80ed' },
            itemStyle: { color: '#2f80ed' },
            areaStyle: { color: 'rgba(47, 128, 237, 0.22)' }
          }
        ]
      }
    ]
  }
})
</script>

<style scoped>
.persona-shell {
  display: grid;
  grid-template-rows: auto auto auto auto auto 1fr;
  gap: 14px;
  overflow-y: auto;
  min-height: 0;
}

.panel-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.panel-head h2 {
  margin: 2px 0 0;
  font-size: 1.08rem;
  color: #1f2a37;
}

.panel-kicker {
  margin: 0 0 8px 0;
  text-transform: uppercase;
  font-size: 0.67rem;
  letter-spacing: 0.08em;
  color: #7a8797;
  font-weight: 700;
}

.online-dot {
  background: #edf9f2;
  border: 1px solid #c5ead3;
  color: #2d9a58;
  font-size: 0.65rem;
  font-weight: 700;
  padding: 4px 8px;
  border-radius: 999px;
}

.metric-strip {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
}

.metric-card {
  background: #f8fbff;
  border: 1px solid #dbe6f3;
  border-radius: 10px;
  padding: 10px;
}

.metric-card p {
  margin: 0;
  font-size: 0.68rem;
  color: #6f7f92;
}

.metric-card strong {
  margin-top: 6px;
  display: block;
  color: #243447;
  font-size: 0.9rem;
}

.profile-box,
.recent-box {
  background: #f9fbff;
  border: 1px solid #dbe6f3;
  border-radius: 10px;
  padding: 12px;
}

.profile-box p {
  margin: 0;
  color: #556579;
  font-size: 0.84rem;
  line-height: 1.6;
}

.recent-list {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 8px;
}

.recent-list button {
  border: 1px solid #d4e2f6;
  background: #f2f7ff;
  color: #4876a8;
  border-radius: 999px;
  padding: 3px 8px;
  font-size: 0.7rem;
}

.empty-text {
  margin: 8px 0 0;
  font-size: 0.75rem;
  color: #73849a;
}

.tag-cloud {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.tag-chip {
  background: #eef4ff;
  border: 1px solid #d3e1f5;
  color: #476d9a;
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 0.78rem;
  cursor: default;
}

.radar-wrap {
  min-height: 230px;
}

.radar-chart {
  height: 230px;
  width: 100%;
}
</style>
