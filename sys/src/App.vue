<template>
  <div class="app-shell">
    <header class="topbar panel">
      <div class="title-group">
        <p class="kicker">MGRec RECOMMENDATION</p>
        <h1>可解释性多模态推荐演示系统</h1>
        <p class="subtitle">图协同过滤 + Qwen3-VL-8B 多模态大模型重排序与解释生成</p>
        <div class="top-meta">
          <span class="meta-chip online">状态: 运行中</span>
          <span class="meta-chip">用户: {{ personaDisplayName }}</span>
          <span class="meta-chip">模式: 在线</span>
        </div>
      </div>

      <div class="top-actions">
        <label class="scene-switch">
          <span>场景切换</span>
          <select v-model="sceneConfig" @change="handleSceneChange">
            <option value="microlens">MicroLens 短视频</option>
            <option value="amazon">Amazon 电商</option>
          </select>
        </label>

        <button type="button" class="btn btn-secondary" @click="simulateZeroShotUpload" :disabled="!sessionId || uploading">
          {{ uploading ? '新品解析中...' : '模拟发布新品' }}
        </button>

        <button type="button" class="btn btn-danger" @click="logout" :disabled="!sessionId">
          重置会话
        </button>
      </div>
    </header>

    <section v-if="!sessionId" class="landing">
      <div class="landing-header">
        <div class="landing-title">
          <h2>选择用户画像开始体验</h2>
          <p class="landing-desc">不同用户类型将触发不同的推荐策略与解释生成方式</p>
        </div>
        <div class="landing-badges">
          <span class="info-badge">LightGCN 图召回</span>
          <span class="info-badge">ISMG 模态融合</span>
          <span class="info-badge">LLM 可解释重排</span>
        </div>
      </div>

      <div class="persona-grid">
        <template v-if="sceneConfig === 'microlens'">
          <button type="button" class="persona-card card-gradient" style="--card-accent: #6366f1; --card-glow: rgba(99,102,241,0.15)" @click="initPersona('microlens_fan', ['短视频', '时尚', '娱乐'])">
            <img class="card-icon" src="./pic/microlens/短视频爱好者.png" alt="" />
            <p class="card-kicker senior">资深用户</p>
            <h3>短视频爱好者</h3>
            <p>日均刷视频 2 小时以上，偏爱时尚穿搭、搞笑段子和生活记录类短视频，互动频繁，收藏夹分类细致。</p>
            <span class="card-foot">适合演示短视频推荐</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #f59e0b; --card-glow: rgba(245,158,11,0.15)" @click="initPersona('foodie_vlogger', ['美食', '烹饪', '生活'])">
            <img class="card-icon" src="./pic/microlens/美食探店达人.png" alt="" />
            <p class="card-kicker senior">资深用户</p>
            <h3>美食探店达人</h3>
            <p>热爱美食和烹饪，喜欢收藏各种菜谱和探店视频，经常按照视频教程复刻菜品，对食材和摆盘有较高要求。</p>
            <span class="card-foot">适合演示美食内容推荐</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #ec4899; --card-glow: rgba(236,72,153,0.15)" @click="initPersona('anime_collector', ['二次元', '动画', '游戏'])">
            <img class="card-icon" src="./pic/microlens/二次元追番族.png" alt="" />
            <p class="card-kicker senior">资深用户</p>
            <h3>二次元追番族</h3>
            <p>沉迷二次元文化，追番看漫画，对动画和游戏类短视频有极高兴趣，常关注声优资讯和新番预告，活跃于二次元社区。</p>
            <span class="card-foot">适合演示二次元内容推荐</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #8b5cf6; --card-glow: rgba(139,92,246,0.15)" @click="initPersona('drift', ['美妆', '户外探索', '生活方式'])">
            <img class="card-icon" src="./pic/microlens/兴趣漂移者.png" alt="" />
            <p class="card-kicker senior">资深用户</p>
            <h3>兴趣漂移者</h3>
            <p>前期以美妆内容为主，近期逐步向户外探索和旅行方向迁移，关注风格与实用性的平衡，属于兴趣迁移型用户。</p>
            <span class="card-foot">适合演示实时响应能力</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #10b981; --card-glow: rgba(16,185,129,0.15)" @click="initPersona('fitness_fan', ['健身', '运动', '健康'])">
            <img class="card-icon" src="./pic/microlens/健身达人.png" alt="" />
            <p class="card-kicker senior">资深用户</p>
            <h3>健身达人</h3>
            <p>热爱健身和运动，喜欢收藏各种训练教程和健康饮食内容，关注增肌减脂、跑步骑行等话题，对运动装备有购买需求。</p>
            <span class="card-foot">适合演示运动内容推荐</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #0ea5e9; --card-glow: rgba(14,165,233,0.15)" @click="initPersona('travel_vlog', ['旅行', '风景', '户外'])">
            <img class="card-icon" src="./pic/microlens/旅行博主.png" alt="" />
            <p class="card-kicker senior">资深用户</p>
            <h3>旅行博主</h3>
            <p>喜欢旅行和探索，对各地风景、文化、美食类短视频有极高兴趣，经常收藏目的地攻略和小众景点推荐。</p>
            <span class="card-foot">适合演示旅行内容推荐</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #f43f5e; --card-glow: rgba(244,63,94,0.15)" @click="initPersona('niche_explorer', ['小众品牌', '独立设计', '复古'])">
            <img class="card-icon" src="./pic/microlens/小众探索者.png" alt="" />
            <p class="card-kicker novel">新奇用户</p>
            <h3>小众探索者</h3>
            <p>偏好冷门和小众领域，喜欢挖掘独立设计师品牌和独特复古风格，不随大流，追求个性化内容和长尾推荐。</p>
            <span class="card-foot">适合演示长尾推荐能力</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #64748b; --card-glow: rgba(100,116,139,0.15)" @click="openColdStart">
            <img class="card-icon" src="./pic/microlens/冷启动极客.png" alt="" />
            <p class="card-kicker cold">全新用户</p>
            <h3>冷启动极客</h3>
            <p>零历史行为数据，仅依赖用户主动选择的兴趣标签与内容侧多模态特征进行推荐，考验系统冷启动能力。</p>
            <span class="card-foot">适合演示大模型兜底能力</span>
          </button>
        </template>

        <template v-else>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #dc2626; --card-glow: rgba(220,38,38,0.15)" @click="initPersona('amazon_shopper', ['时尚', '穿搭', '好物'])">
            <img class="card-icon" src="./pic/amazon/时尚购物达人.png" alt="" />
            <p class="card-kicker senior">资深用户</p>
            <h3>时尚购物达人</h3>
            <p>喜欢购物，关注服饰鞋包、轻奢品牌和潮流新品，月均下单多次，对穿搭推荐和限时折扣高度敏感。</p>
            <span class="card-foot">适合演示电商推荐</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #059669; --card-glow: rgba(5,150,105,0.15)" @click="initPersona('sports_active', ['户外', '运动', '跑步'])">
            <img class="card-icon" src="./pic/amazon/高活运动迷.png" alt="" />
            <p class="card-kicker senior">资深用户</p>
            <h3>高活运动迷</h3>
            <p>历史交互密集，偏好户外装备、机能服饰与强反馈体验，经常浏览运动鞋和健身器材，购买转化率高。</p>
            <span class="card-foot">适合演示协同过滤强信号</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #b45309; --card-glow: rgba(180,83,9,0.15)" @click="initPersona('luxury_collector', ['轻奢', '品牌', '品质'])">
            <img class="card-icon" src="./pic/amazon/轻奢收藏家.png" alt="" />
            <p class="card-kicker senior">资深用户</p>
            <h3>轻奢收藏家</h3>
            <p>偏爱设计师品牌和轻奢单品，注重品质与格调，偏好真皮材质和经典配色，对价格敏感度较低。</p>
            <span class="card-foot">适合演示高端品牌推荐</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #1d4ed8; --card-glow: rgba(29,78,216,0.15)" @click="initPersona('sneaker_collector', ['运动鞋', '经典款', 'Nike'])">
            <img class="card-icon" src="./pic/amazon/潮鞋收藏家.png" alt="" />
            <p class="card-kicker senior">资深用户</p>
            <h3>潮鞋收藏家</h3>
            <p>热衷于各类运动鞋和经典鞋款，对球鞋文化有深入研究，关注限量发售和联名配色，收藏了大量鞋款。</p>
            <span class="card-foot">适合演示鞋类推荐</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #c026d3; --card-glow: rgba(192,38,211,0.15)" @click="initPersona('women_fashion', ['女装', '外套', '手袋'])">
            <img class="card-icon" src="./pic/amazon/女装穿搭师.png" alt="" />
            <p class="card-kicker senior">资深用户</p>
            <h3>女装穿搭师</h3>
            <p>关注女装潮流，喜欢收集各类外套、靴子和手袋，对季节搭配和场合穿搭有独到见解，分享欲强。</p>
            <span class="card-foot">适合演示女装推荐</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #0d9488; --card-glow: rgba(13,148,136,0.15)" @click="initPersona('niche_explorer', ['小众品牌', '独立设计', '限量款'])">
            <img class="card-icon" src="./pic/amazon/小众探索者.png" alt="" />
            <p class="card-kicker novel">新奇用户</p>
            <h3>小众探索者</h3>
            <p>偏好冷门领域，喜欢挖掘小众品牌和独立设计师作品，追求限量款和独特风格，不愿随大流。</p>
            <span class="card-foot">适合演示长尾推荐能力</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #ea580c; --card-glow: rgba(234,88,12,0.15)" @click="initPersona('trend_chaser', ['联名款', '限定', '首发'])">
            <img class="card-icon" src="./pic/amazon/潮流追踪者.png" alt="" />
            <p class="card-kicker novel">新奇用户</p>
            <h3>潮流追踪者</h3>
            <p>紧跟社交媒体热点，对新兴品牌和联名款有敏锐嗅觉，喜欢第一时间入手首发新品，分享开箱体验。</p>
            <span class="card-foot">适合演示趋势捕捉能力</span>
          </button>
          <button type="button" class="persona-card card-gradient" style="--card-accent: #64748b; --card-glow: rgba(100,116,139,0.15)" @click="openColdStart">
            <img class="card-icon" src="./pic/amazon/冷启动极客.png" alt="" />
            <p class="card-kicker cold">全新用户</p>
            <h3>冷启动极客</h3>
            <p>零历史行为数据，仅依赖用户主动选择的兴趣标签与商品多模态特征进行推荐，考验系统冷启动能力。</p>
            <span class="card-foot">适合演示大模型兜底能力</span>
          </button>
        </template>
      </div>
    </section>

    <section v-else class="dashboard-grid">
      <LeftPersona
        :userSession="userSession"
        :profileText="profileText"
        :personaPanel="personaPanel"
        :sceneName="sceneLabel"
        :recentClicks="recentClicks"
      />

      <main class="main-panel panel">
        <section class="metrics-row">
          <article class="metric-card">
            <p class="kicker">Recommended</p>
            <strong>{{ displayRecommended }}</strong>
            <span>当前推荐条目</span>
          </article>
          <article class="metric-card">
            <p class="kicker">Stage</p>
            <strong>{{ displayStage }}</strong>
            <span>当前阶段</span>
          </article>
          <article class="metric-card">
            <p class="kicker">Personalized</p>
            <strong>{{ displayPersonalized }}%</strong>
            <span>个性化占比</span>
          </article>
          <article class="metric-card">
            <p class="kicker">Recall Latency</p>
            <strong>{{ displayLatency }} ms</strong>
            <span>召回耗时</span>
          </article>
        </section>

        <section class="list-head">
          <div>
            <p class="kicker">Recommendation Stream</p>
            <h2>{{ stageLabel === '随机' ? '随机推荐候选' : stageLabel === '召回' ? '召回候选集' : '最终推荐结果' }}</h2>
          </div>
          <div class="head-actions">
            <button type="button" class="btn btn-ghost" @click="refreshRandom" :disabled="loadingStage !== null">刷新视图</button>
            <button type="button" class="btn btn-secondary" @click="triggerRecall" :disabled="loadingStage !== null">
              {{ loadingStage === 'recall' ? '召回中...' : '执行召回' }}
            </button>
            <button type="button" class="btn btn-primary" @click="triggerRerank" :disabled="loadingStage !== null || !candidates.length">
              {{ loadingStage === 'rerank' ? '重排中...' : '执行重排' }}
            </button>
          </div>
        </section>

        <section class="recommend-list">
          <div v-if="loadingStage" class="loading-box">
            <div class="spinner"></div>
            <p>{{ loadingStage === 'recall' ? '正在执行图召回计算...' : '正在执行 LLM 重排与解释生成...' }}</p>
          </div>

          <div v-if="playingVideo" class="video-modal-backdrop" @click="playingVideo = null">
            <div class="video-modal" @click.stop>
              <div class="video-header">
                <h3>{{ playingVideoTitle }}</h3>
                <button class="close-btn" type="button" @click="playingVideo = null">关闭</button>
              </div>
              <video class="video-player" controls autoplay>
                <source :src="playingVideo" type="video/mp4" />
                您的浏览器不支持视频播放。
              </video>
            </div>
          </div>

          <article
            v-for="(item, index) in recommendations"
            :key="item.item_id"
            class="recommend-card fade-in-up"
            :class="{ active: selectedItem?.item_id === item.item_id, 'is-new': item.white_box_metrics?.is_new_product }"
            :style="{ animationDelay: `${index * 60}ms` }"
            @click="selectItem(item)"
          >
            <div class="cover-wrap" :class="{ 'has-video': sceneConfig === 'microlens' }">
              <img :src="item.metadata.img_url" :alt="item.metadata.title" />
              <span class="rank-badge">{{ item.white_box_metrics?.is_new_product ? 'NEW' : (stageLabel === '随机' ? '#' : 'Top') }} {{ item.white_box_metrics?.is_new_product ? '' : index + 1 }}</span>
              <div
                v-if="sceneConfig === 'microlens'"
                class="video-overlay"
                @click.stop="playVideo(item)"
              >
                <div class="play-icon">
                  <svg viewBox="0 0 24 24" fill="currentColor">
                    <path d="M8 5v14l11-7z" />
                  </svg>
                </div>
                <span class="play-hint">点击播放</span>
              </div>
            </div>

            <div class="card-body">
              <div class="row-between">
                <h3>{{ item.metadata.title }}</h3>
                <span v-if="item.score" class="score-pill">{{ (item.score * 100).toFixed(1) }}%</span>
              </div>

              <div v-if="item.logic_badge" class="logic-row">
                <span class="logic-pill">{{ item.logic_badge?.dominant }}主导 {{ item.logic_badge?.percent }}%</span>
                <span class="light-pill">点击查看白盒解释</span>
              </div>

              <p v-if="item.llm_reasoning_text && !item.llm_reasoning_text.includes('随机候选')" class="reason-abstract has-reason">{{ item.llm_reasoning_text }}</p>
              <p v-else class="reason-abstract random-hint">随机候选，点击召回查看个性化推荐</p>

              <div v-if="item.white_box_metrics" class="row-between action-row">
                <div class="tag-row">
                  <span v-for="tag in (item.white_box_metrics?.attribution_matched_tags || []).slice(0, 3)" :key="tag">{{ tag }}</span>
                </div>
                <div class="btn-row">
                  <button type="button" @click.stop="sendFeedback(item.item_id, 'up')">理由准确</button>
                  <button type="button" @click.stop="sendFeedback(item.item_id, 'down')">理由存疑</button>
                </div>
              </div>
            </div>
          </article>

          <div v-if="!loadingStage && !recommendations.length" class="empty-box">
            还没有推荐结果，请选择角色登录开始演示。
          </div>
        </section>
      </main>

      <aside class="right-col" v-if="selectedItem">
        <RightInspector :item="selectedItem" @close="selectedItem = null" />
      </aside>
    </section>

    <div v-if="feedbackModal.show" class="modal-mask" @click.self="closeFeedbackModal">
      <section class="modal-panel feedback-modal">
        <p class="kicker">DPO 反馈收集</p>
        <h3>反馈理由存疑</h3>
        <p class="feedback-desc">请选择您认为不合适的原因，该反馈将用于后续离线 DPO 强化学习优化推荐理由生成质量。</p>
        <div class="feedback-options">
          <button
            v-for="opt in feedbackOptions"
            :key="opt.key"
            type="button"
            class="feedback-opt"
            :class="{ picked: feedbackModal.selectedOption === opt.key }"
            @click="feedbackModal.selectedOption = opt.key"
          >{{ opt.label }}</button>
          <textarea
            v-if="feedbackModal.selectedOption === 'other'"
            v-model="feedbackModal.customReason"
            class="feedback-textarea"
            placeholder="请描述具体原因..."
            rows="3"
          ></textarea>
        </div>
        <div class="modal-actions">
          <button type="button" @click="closeFeedbackModal">取消</button>
          <button type="button" class="primary" :disabled="!feedbackModal.selectedOption" @click="submitFeedback">提交反馈</button>
        </div>
        <p class="feedback-note">提交后系统将记录该反馈，用于离线 DPO 强化学习持续优化推荐策略。</p>
      </section>
    </div>

    <div v-if="showColdStartModal" class="modal-mask">
      <section class="modal-panel">
        <p class="kicker">Cold-start Questionnaire</p>
        <h3>选择 2-3 个初始偏好标签</h3>
        <div class="tag-pick-row">
          <button
            type="button"
            v-for="tag in coldStartOptions"
            :key="tag"
            @click="toggleTag(tag)"
            :class="{ picked: selectedTags.includes(tag) }"
          >
            {{ tag }}
          </button>
        </div>
        <div class="modal-actions">
          <button type="button" @click="showColdStartModal = false">取消</button>
          <button type="button" class="primary" :disabled="selectedTags.length < 2" @click="submitColdStart">
            进入系统
          </button>
        </div>
      </section>
    </div>

    <transition name="toast">
      <div v-if="toastMsg" class="toast-msg">{{ toastMsg }}</div>
    </transition>
  </div>
</template>

<script setup>
import { computed, reactive, ref } from 'vue'
import LeftPersona from './components/LeftPersona.vue'
import RightInspector from './components/RightInspector.vue'
import { mockService } from './mock/mockService'

const sessionId = ref(null)
const sceneConfig = ref('microlens')
const loadingStage = ref(null)
const uploading = ref(false)
const feedbackModal = ref({ show: false, itemId: null, signal: null, selectedOption: null, customReason: '' })
const toastMsg = ref('')
let toastTimer = null
const showToast = (msg) => {
  toastMsg.value = msg
  clearTimeout(toastTimer)
  toastTimer = setTimeout(() => { toastMsg.value = '' }, 2500)
}
const feedbackOptions = [
  { key: 'reason_irrelevant', label: '推荐理由与内容不相关' },
  { key: 'reason_vague', label: '理由描述过于笼统' },
  { key: 'wrong_persona', label: '理由与我的人设不匹配' },
  { key: 'item_mismatch', label: '该内容本身不适合我' },
  { key: 'other', label: '其他原因' }
]
const currentStage = ref('random') // 'random' | 'recall' | 'rerank'
const hasRecalled = ref(false)

const showColdStartModal = ref(false)
const selectedTags = ref([])
const coldStartOptions = ['时尚', '穿搭', '户外', '运动', '美食', '二次元', '科技', '轻奢', '复古', '游戏']

const profileText = ref('')
const personaPanel = ref({})
const recommendations = ref([])
const candidates = ref([])
const selectedItem = ref(null)
const recentClicks = ref([])
const playingVideo = ref(null)
const playingVideoTitle = ref('')

const userSession = reactive({
  type: '',
  tags: [],
  interaction_count: 0
})

const dashboardMetrics = reactive({
  recommended_items: 0,
  personalized_ratio: 0,
  fallback_ratio: 0,
  catalog_usage: 0
})

const recallMetrics = reactive({
  latency_ms: 0,
  coverage: 0,
  personalized_share: 0
})

const sceneLabel = computed(() => (sceneConfig.value === 'microlens' ? 'MicroLens' : 'Amazon'))
const stageLabel = computed(() => {
  if (currentStage.value === 'random') return '随机'
  if (currentStage.value === 'recall') return '召回'
  return '重排'
})

const isInitial = computed(() => !hasRecalled.value)
const displayRecommended = computed(() => isInitial.value ? Math.floor(30000 + Math.random() * 50000) : dashboardMetrics.recommended_items)
const displayLatency = computed(() => isInitial.value ? Math.floor(80 + Math.random() * 120) : recallMetrics.latency_ms)
const displayPersonalized = computed(() => isInitial.value ? (60 + Math.random() * 25).toFixed(1) : (dashboardMetrics.personalized_ratio * 100).toFixed(1))
const displayStage = computed(() => isInitial.value ? '待执行' : stageLabel.value)

const personaDisplayName = computed(() => {
  if (!sessionId.value) return '未登录'
  const names = {
    geek_new: '冷启动极客',
    sports_active: '高活运动迷',
    drift: '兴趣漂移者',
    microlens_fan: '短视频爱好者',
    amazon_shopper: '时尚购物达人',
    foodie_vlogger: '美食探店达人',
    anime_collector: '二次元追番族',
    luxury_collector: '轻奢收藏家',
    niche_explorer: '小众探索者',
    trend_chaser: '潮流追踪者',
    fitness_fan: '健身达人',
    travel_vlog: '旅行博主',
    sneaker_collector: '潮鞋收藏家',
    women_fashion: '女装穿搭师'
  }
  return names[userSession.type] || '实验用户'
})

const openColdStart = () => {
  selectedTags.value = []
  showColdStartModal.value = true
}

const toggleTag = (tag) => {
  if (selectedTags.value.includes(tag)) {
    selectedTags.value = selectedTags.value.filter((t) => t !== tag)
    return
  }
  if (selectedTags.value.length < 3) selectedTags.value.push(tag)
}

const submitColdStart = async () => {
  showColdStartModal.value = false
  await initPersona('geek_new', selectedTags.value)
}

const handleSceneChange = () => {
  if (sessionId.value) {
    currentStage.value = 'random'
    loadRandomRecommendations()
  }
}

const initPersona = async (type, tags = []) => {
  try {
    const data = await mockService.initPersona({ persona_type: type, tags })
    if (data.status !== 'success') return

    sessionId.value = data.session_id
    profileText.value = data.profile_text
    personaPanel.value = data.persona_panel || {}
    selectedItem.value = null

    userSession.type = type
    userSession.tags = tags
    userSession.interaction_count = 0
    recentClicks.value = []

    Object.assign(dashboardMetrics, {
      recommended_items: 0,
      personalized_ratio: 0,
      fallback_ratio: 0,
      catalog_usage: 0
    })

    Object.assign(recallMetrics, {
      latency_ms: 0,
      coverage: 0,
      personalized_share: 0
    })

    currentStage.value = 'random'
    loadRandomRecommendations()
  } catch (error) {
    console.error(error)
    alert('Mock 服务初始化失败，请检查 src/mock 文件。')
  }
}

const logout = () => {
  sessionId.value = null
  profileText.value = ''
  personaPanel.value = {}
  recommendations.value = []
  candidates.value = []
  selectedItem.value = null
  recentClicks.value = []
  userSession.type = ''
  userSession.tags = []
  userSession.interaction_count = 0
  currentStage.value = 'random'
  hasRecalled.value = false
}

const loadRandomRecommendations = async () => {
  if (!sessionId.value) return
  const data = await mockService.getRandomRecommendations({
    scene: sceneConfig.value
  })
  recommendations.value = data.recommendations || []
  candidates.value = []
  dashboardMetrics.recommended_items = recommendations.value.length
  dashboardMetrics.personalized_ratio = 0
  dashboardMetrics.catalog_usage = 0.3
}

const refreshRandom = async () => {
  if (currentStage.value === 'random') {
    await loadRandomRecommendations()
  } else if (currentStage.value === 'recall') {
    await triggerRecall()
  } else {
    await triggerRerank()
  }
}

const triggerRecall = async () => {
  if (!sessionId.value) return

  loadingStage.value = 'recall'
  selectedItem.value = null

  try {
    const recallData = await mockService.triggerRecall({
      session_id: sessionId.value,
      scene: sceneConfig.value
    })
    Object.assign(recallMetrics, recallData.recall_metrics || {})

    const candidatesData = await mockService.getCandidates({
      session_id: sessionId.value,
      scene: sceneConfig.value
    })

    candidates.value = candidatesData.candidates || []
    recommendations.value = candidates.value
    dashboardMetrics.recommended_items = recommendations.value.length
    dashboardMetrics.personalized_ratio = 0.4 + Math.random() * 0.3
    currentStage.value = 'recall'
    hasRecalled.value = true
  } catch (error) {
    console.error(error)
  } finally {
    loadingStage.value = null
  }
}

const triggerRerank = async () => {
  if (!sessionId.value) return

  loadingStage.value = 'rerank'
  selectedItem.value = null

  try {
    const rerankData = await mockService.getRecommendations({
      session_id: sessionId.value,
      scene: sceneConfig.value
    })

    recommendations.value = rerankData.recommendations || []
    Object.assign(dashboardMetrics, rerankData.dashboard_metrics || {})
    selectedItem.value = recommendations.value[0] || null
    currentStage.value = 'rerank'
    hasRecalled.value = true
  } catch (error) {
    console.error(error)
  } finally {
    loadingStage.value = null
  }
}

const selectItem = (item) => {
  selectedItem.value = item
  recordInteraction(item.item_id, item.metadata?.title || item.item_id)
}

const simulateZeroShotUpload = async () => {
  if (!sessionId.value || uploading.value) return

  uploading.value = true
  try {
    const data = await mockService.itemUpload({
      scene: sceneConfig.value
    })

    if (data.inserted_item_data) {
      // 将新品添加到推荐列表头部，带特殊标记
      const newRecommendation = {
        item_id: data.inserted_item_data.item_id,
        metadata: {
          title: data.inserted_item_data.title,
          img_url: data.inserted_item_data.img_url
        },
        score: 0.95,
        logic_badge: {
          dominant: '视觉',
          percent: 85
        },
        llm_reasoning_text: '新品上架，内容新颖，与您的偏好匹配。',
        white_box_metrics: {
          attribution_matched_tags: data.inserted_item_data.tags,
          is_new_product: true
        }
      }
      recommendations.value.unshift(newRecommendation)
      dashboardMetrics.recommended_items = recommendations.value.length
    }
  } catch (error) {
    console.error(error)
  } finally {
    uploading.value = false
  }
}

const sendFeedback = async (itemId, signal) => {
  if (signal === 'down') {
    feedbackModal.value = { show: true, itemId, signal: 'down', selectedOption: null, customReason: '' }
    return
  }
  try {
    await mockService.rlhfFeedback({
      session_id: sessionId.value,
      item_id: itemId,
      signal: 'up'
    })
    const target = recommendations.value.find((x) => x.item_id === itemId)
    recordInteraction(itemId, target?.metadata?.title || itemId)
    showToast('已记录正面反馈，将用于 DPO 强化学习')
  } catch (error) {
    console.error(error)
  }
}

const submitFeedback = async () => {
  const { itemId, selectedOption, customReason } = feedbackModal.value
  if (!itemId) return
  try {
    const reason = selectedOption === 'other' && customReason ? customReason : selectedOption
    await mockService.rlhfFeedback({
      session_id: sessionId.value,
      item_id: itemId,
      signal: reason || 'down'
    })
    feedbackModal.value = { show: false, itemId: null, signal: null, selectedOption: null, customReason: '' }
    showToast('已记录负面反馈，将用于离线 DPO 强化学习优化')
  } catch (error) {
    console.error(error)
  }
}

const closeFeedbackModal = () => {
  feedbackModal.value = { show: false, itemId: null, signal: null, selectedOption: null, customReason: '' }
}

const playVideo = (item) => {
  if (!item.metadata?.video_path) {
    alert('视频路径未配置')
    return
  }
  playingVideo.value = item.metadata.video_path
  playingVideoTitle.value = item.metadata.title
  recordInteraction(item.item_id, item.metadata?.title || item.item_id)
}

const recordInteraction = async (itemId, title) => {
  if (!sessionId.value) return

  const result = await mockService.interact({
    session_id: sessionId.value,
    item_id: itemId
  })
  if (result.status !== 'success') return

  userSession.interaction_count += 1
  const existingIndex = recentClicks.value.findIndex(c => c.item_id === itemId)
  if (existingIndex >= 0) {
    recentClicks.value.splice(existingIndex, 1)
  }
  recentClicks.value = [{ item_id: itemId, title }, ...recentClicks.value].slice(0, 8)
}
</script>
