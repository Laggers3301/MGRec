import { PERSONA_TEMPLATES, SCENE_DATASETS } from './mockDataset.js'

const sessions = new Map()
const uploadedByScene = {
  microlens: [],
  amazon: []
}

const shuffleArray = (array) => {
  const newArray = [...array]
  for (let i = newArray.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [newArray[i], newArray[j]] = [newArray[j], newArray[i]];
  }
  return newArray;
}

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

const uid = () => `mock-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`

const normalize = (arr) => {
  const sum = arr.reduce((acc, val) => acc + val, 0) || 1
  return arr.map((x) => x / sum)
}

const dominantModality = (modality) => {
  const key = Object.entries(modality).sort((a, b) => b[1] - a[1])[0][0]
  if (key === 'vision') return '视觉'
  if (key === 'text') return '文本'
  return '音频'
}

const profileTextOf = (template, tags) => {
  const picked = tags.length ? tags : template.word_cloud.slice(0, 3)
  const desc = template.description.replace(/[。.!]+$/, '')
  return `你是${template.name}：${desc}。当前显式偏好标签为 ${picked.join('、')}，系统将优先融合语义与协同信号进行重排解释。`
}

const sceneItems = (scene) => [...SCENE_DATASETS[scene], ...uploadedByScene[scene]]

const collectRecentTags = (history, scene) => {
  const items = sceneItems(scene)
  const idSet = new Set(history)
  const tags = []
  items.forEach((item) => {
    if (idSet.has(item.item_id)) {
      tags.push(...item.tags)
    }
  })
  return tags
}

const PERSONA_ITEM_BOOST = {
  anime_collector: {
    high: ['ML-001', 'ML-004', 'ML-007'],
    mid: ['ML-003', 'ML-009'],
    low: ['ML-002', 'ML-008'],
    boost: 0.45
  },
  foodie_vlogger: {
    high: ['ML-002', 'ML-008'],
    mid: ['ML-005'],
    low: ['ML-001', 'ML-004', 'ML-007'],
    boost: 0.45
  },
  microlens_fan: {
    high: ['ML-003', 'ML-009', 'ML-001'],
    mid: ['ML-004', 'ML-007', 'ML-010'],
    low: [],
    boost: 0.4
  },
  fitness_fan: {
    high: ['ML-006'],
    mid: ['ML-003', 'ML-009'],
    low: ['ML-001', 'ML-004', 'ML-007'],
    boost: 0.4
  },
  travel_vlog: {
    high: ['ML-008', 'ML-002'],
    mid: ['ML-005'],
    low: ['ML-001', 'ML-004', 'ML-007'],
    boost: 0.4
  },
  drift: {
    high: ['ML-005', 'ML-006', 'ML-010'],
    mid: ['ML-003', 'ML-008', 'ML-002'],
    low: [],
    boost: 0.35
  },
  luxury_collector: {
    high: ['B00006J0F9', 'B00006J0F3', 'B00006J0F5'],
    mid: ['B00006J0F6', 'B00006J0FB'],
    low: ['B00006J0F0', 'B00006J0F1'],
    boost: 0.45
  },
  sneaker_collector: {
    high: ['B00006J0F2', 'B00006J0F4', 'B00006J0F8'],
    mid: ['B00006J0F7', 'B00006J0FA'],
    low: ['B00006J0F9', 'B00006J0F3'],
    boost: 0.45
  },
  women_fashion: {
    high: ['B00006J0F9', 'B00006J0F3', 'B00006J0F6', 'B00006J0FB'],
    mid: ['B00006J0F5'],
    low: ['B00006J0F0', 'B00006J0F1'],
    boost: 0.45
  },
  sports_active: {
    high: ['B00006J0F4', 'B00006J0F2', 'B00006J0F8'],
    mid: ['B00006J0F7', 'B00006J0FA'],
    low: ['B00006J0F9', 'B00006J0F3'],
    boost: 0.45
  },
  amazon_shopper: {
    high: ['B00006J0F0', 'B00006J0F1', 'B00006J0F5'],
    mid: ['B00006J0F2', 'B00006J0F4', 'B00006J0F7'],
    low: [],
    boost: 0.4
  },
  geek_new: {
    high: [],
    mid: [],
    low: [],
    boost: 0,
    tagBoosts: {
      '美食': { high: ['ML-002', 'ML-008'], mid: ['ML-005'] },
      '运动': { high: ['ML-006'], mid: ['ML-003'] },
      '二次元': { high: ['ML-001', 'ML-004', 'ML-007'], mid: ['ML-003'] },
      '动漫': { high: ['ML-001', 'ML-007'], mid: ['ML-004'] },
      '游戏': { high: ['ML-004'], mid: ['ML-001'] },
      '搞笑': { high: ['ML-003', 'ML-009'], mid: ['ML-001'] },
      '音乐': { high: ['ML-006'], mid: [] },
      '影视': { high: ['ML-010'], mid: ['ML-005'] },
      '生活': { high: ['ML-005', 'ML-008'], mid: ['ML-002'] },
      '时尚': { high: [], mid: [] },
      '科技': { high: [], mid: [] },
      '户外': { high: ['ML-008'], mid: ['ML-002'] },
      '旅行': { high: ['ML-008', 'ML-002'], mid: ['ML-005'] },
      'Men': { high: ['B00006J0F0', 'B00006J0F1', 'B00006J0F2'], mid: ['B00006J0F4'] },
      'Women': { high: ['B00006J0F9', 'B00006J0F3', 'B00006J0F6'], mid: ['B00006J0F5'] },
      'Clothing': { high: ['B00006J0F0', 'B00006J0F1', 'B00006J0F3'], mid: ['B00006J0F9'] },
      'Shoes': { high: ['B00006J0F2', 'B00006J0F4', 'B00006J0F8'], mid: ['B00006J0F7'] },
      'T-Shirts': { high: ['B00006J0F0'], mid: [] },
      'Jeans': { high: ['B00006J0F1'], mid: [] },
      'Jackets': { high: ['B00006J0F3'], mid: ['B00006J0F9'] },
      'Handbags': { high: ['B00006J0F9'], mid: ['B00006J0F3'] },
      'Boots': { high: ['B00006J0F6', 'B00006J0FB'], mid: [] },
      'Sneakers': { high: ['B00006J0F2', 'B00006J0F4', 'B00006J0F8'], mid: ['B00006J0F7'] },
      'Sunglasses': { high: ['B00006J0F5'], mid: [] },
      'Sportswear': { high: ['B00006J0F4', 'B00006J0F2'], mid: ['B00006J0F0'] },
      'Outdoor': { high: ['B00006J0F3'], mid: [] }
    }
  },
  niche_explorer: {
    high: ['ML-010', 'ML-004', 'ML-006'],
    mid: ['ML-009', 'ML-001', 'ML-007'],
    low: [],
    boost: 0.4
  },
  trend_chaser: {
    high: ['ML-003', 'ML-009', 'ML-001'],
    mid: ['ML-005', 'ML-007', 'ML-010'],
    low: [],
    boost: 0.4
  }
}

const scoreItem = (item, session, scene) => {
  const baseTags = [...session.tags, ...session.persona.word_cloud]
  const recentTags = collectRecentTags(session.history, scene)

  const overlapBase = item.tags.filter((t) => baseTags.includes(t)).length
  const overlapRecent = item.tags.filter((t) => recentTags.includes(t)).length

  const modalityWeights = normalize([
    item.modality.vision,
    item.modality.text,
    item.modality.audio
  ])

  const behaviorBoost = Math.min(session.history.length * 0.045, 0.28)

  const tagMatchScore = overlapBase * 0.5 + overlapRecent * 0.25
  const modalityScore = modalityWeights[0] * 0.15

  let personaBoost = 0
  const personaConfig = PERSONA_ITEM_BOOST[session.persona_type]
  if (personaConfig) {
    if (personaConfig.tagBoosts && session.persona_type === 'geek_new') {
      let maxTagBoost = 0
      for (const tag of session.tags) {
        const tagConfig = personaConfig.tagBoosts[tag]
        if (tagConfig) {
          if (tagConfig.high.includes(item.item_id)) {
            maxTagBoost = Math.max(maxTagBoost, 0.45)
          } else if (tagConfig.mid.includes(item.item_id)) {
            maxTagBoost = Math.max(maxTagBoost, 0.25)
          }
        }
      }
      personaBoost = maxTagBoost
    } else {
      if (personaConfig.high.includes(item.item_id)) {
        personaBoost = personaConfig.boost
      } else if (personaConfig.mid.includes(item.item_id)) {
        personaBoost = personaConfig.boost * 0.5
      } else if (personaConfig.low && personaConfig.low.includes(item.item_id)) {
        personaBoost = -0.3
      }
    }
  }

  return tagMatchScore + modalityScore + behaviorBoost + personaBoost + Math.random() * 0.05
}

const buildGraphPath = (item, session) => {
  const recent = session.history.slice(-2)
  const neighborA = recent[0] || 'Neighbor-A'
  const neighborB = recent[1] || 'Neighbor-B'
  return {
    nodes: ['User', neighborA, neighborB, item.item_id],
    edges: [
      ['User', neighborA, Number((0.44 + Math.random() * 0.25).toFixed(2))],
      [neighborA, neighborB, Number((0.38 + Math.random() * 0.2).toFixed(2))],
      [neighborB, item.item_id, Number((0.45 + Math.random() * 0.3).toFixed(2))]
    ]
  }
}

const toSimpleRecommendation = (item) => {
  return {
    item_id: item.item_id,
    metadata: {
      title: item.title,
      img_url: item.img_url,
      video_path: item.video_path
    }
  }
}

const PERSONA_REASONS = {
  anime_collector: {
    'ML-001': '古龙主题漫画二创，画风还原度高，剧情幽默反转，完美契合您二次元追番族的内容偏好',
    'ML-004': '游戏角色装扮展示，南瓜铠甲创意十足，二次元风格浓厚，正是您感兴趣的领域',
    'ML-007': '北境家族热血动画，画面精良剧情紧凑，与您追番看漫画的兴趣高度吻合',
    'ML-003': '搞笑神反转内容，娱乐性强，可作为追番间隙的轻松调剂',
    'ML-009': '咸鱼哥幽默日常，风格轻松有趣，与您二次元爱好者的审美有一定契合',
    'ML-005': '生活剧情类内容，与您二次元追番的核心兴趣关联度一般',
    'ML-006': '音乐才艺展示，内容风格与您二次元偏好不太匹配',
    'ML-002': '美食制作内容，与您二次元追番族的兴趣方向差异较大，排序靠后',
    'ML-008': '美食分享日常，与您二次元核心兴趣不太相关，排序靠后',
    'ML-010': '影视剧剪辑内容，非二次元动画类别，与您偏好不太匹配',
    default: '该视频的二次元属性与您追番族的兴趣特征高度匹配'
  },
  foodie_vlogger: {
    'ML-002': '干炒鸭肠制作过程详细，辣椒用量和烹饪手法一目了然，完美匹配您美食探店达人的内容偏好',
    'ML-008': '海胆开箱分享，食材新鲜诱人，视觉呈现力强，与您对美食内容的热爱高度契合',
    'ML-005': '家庭生活剧情，涉及日常饮食场景，与您美食生活类兴趣有一定关联',
    'ML-003': '搞笑反转内容，可作为美食视频间隙的轻松调剂',
    'ML-009': '幽默日常内容，生活气息浓，与您美食达人的生活风格部分匹配',
    'ML-006': '音乐才艺展示，与您美食探店的核心兴趣方向不太一致',
    'ML-001': '二次元漫画内容，与您美食探店达人的偏好差异较大',
    'ML-004': '游戏装扮内容，与您美食领域兴趣不太匹配，排序靠后',
    'ML-007': '热血动画内容，非美食相关，与您偏好不太契合',
    'ML-010': '影视剧剪辑，与您美食探店的核心兴趣不相关',
    default: '该美食内容与您美食探店达人的兴趣标签完美匹配'
  },
  microlens_fan: {
    'ML-003': '神反转剧情，出人意料的结局设计，娱乐性极强，正是您爱看的短视频类型',
    'ML-009': '咸鱼哥以毒攻毒的搞笑日常，节奏轻快笑点密集，短视频刷屏首选',
    'ML-001': '古龙歌漫画二创，画风独特剧情有趣，二次元风格的优质短视频',
    'ML-004': '游戏角色装扮展示，创意十足视觉效果好，符合您对趣味短视频的偏好',
    'ML-007': '热血冒险动画片段，画面精美节奏紧凑，优质动画短视频推荐',
    'ML-010': '黑袍纠察队影视剪辑，角色刻画深刻，剧情张力强，值得一看',
    'ML-005': '生活剧情类短视频，情感共鸣强，贴近日常的内容',
    'ML-006': '音乐才艺展示，视听体验俱佳，适合碎片时间观看',
    'ML-002': '美食制作短视频，烹饪过程详细，适合喜欢生活类内容的您',
    'ML-008': '美食分享日常，轻松治愈的生活向短视频',
    default: '该视频内容风格与您短视频爱好者的兴趣高度匹配'
  },
  fitness_fan: {
    'ML-006': '音乐才艺展示，节奏感强，适合运动时作为背景音乐灵感来源',
    'ML-003': '轻松搞笑内容，健身后放松心情的好选择，节奏轻快不费脑',
    'ML-009': '幽默日常短视频，运动之余的轻松调剂，缓解训练疲劳',
    'ML-005': '生活剧情内容，与健身生活有一定关联但匹配度一般',
    'ML-008': '美食分享内容，健身饮食相关度有限',
    'ML-002': '美食制作内容，与健身饮食搭配关联度不高',
    'ML-001': '二次元漫画内容，与您健身达人的运动兴趣不太匹配',
    'ML-004': '游戏装扮内容，与健身生活方式差异较大',
    'ML-007': '热血动画内容，与健身运动主题不太相关',
    'ML-010': '影视剧剪辑内容，与您健身达人的核心兴趣不太匹配',
    default: '该内容与您健身达人的生活态度和兴趣有一定契合'
  },
  travel_vlog: {
    'ML-008': '海胆美食分享，食材新鲜制作真实，旅行途中探索当地美食的典型内容',
    'ML-002': '干炒鸭肠烹饪过程，充满生活气息的地方美食制作，与您旅行美食探索兴趣契合',
    'ML-005': '家庭生活剧情，贴近生活的真实感与旅行博主记录生活的风格相近',
    'ML-009': '幽默日常内容，轻松有趣的旅途调剂',
    'ML-006': '音乐才艺展示，旅途中的文艺体验',
    'ML-003': '搞笑反转内容，与旅行记录关联度一般',
    'ML-001': '二次元漫画内容，与您旅行博主的户外探索兴趣不太匹配',
    'ML-004': '游戏装扮内容，与旅行生活方式差异较大',
    'ML-007': '热血动画内容，与您旅行记录的核心方向不太相关',
    'ML-010': '影视剧剪辑，与旅行博主的兴趣不太契合',
    default: '该内容的风格与您旅行博主的探索精神有一定契合'
  },
  drift: {
    'ML-005': '生活剧情内容，情感丰富贴近日常，符合您多元兴趣中对生活向内容的偏好',
    'ML-006': '音乐才艺展示，视听体验好，适合兴趣广泛的您',
    'ML-010': '影视剧情剪辑，角色刻画深刻，满足您对不同类型内容的好奇心',
    'ML-003': '搞笑反转内容，轻松有趣，适合多元兴趣的您',
    'ML-008': '美食分享日常，生活气息浓厚，与您多元兴趣中的生活向偏好契合',
    'ML-002': '美食制作过程，烹饪内容详细，有一定观赏价值',
    'ML-009': '幽默日常短视频，节奏轻快，适合碎片时间观看',
    'ML-001': '二次元漫画内容，风格较为特定',
    'ML-004': '游戏装扮内容，类型较为垂直',
    'ML-007': '热血动画内容，二次元属性较强',
    default: '该内容的风格与您兴趣漂移者的多元兴趣有一定匹配'
  },
  luxury_collector: {
    'B00006J0F9': 'Gucci GG Marmont系列手袋，经典双G扣饰，意大利真皮工艺，彰显您轻奢收藏家的高端品味',
    'B00006J0F3': 'The North Face高端户外系列，700蓬鹅绒填充，兼顾品质与功能性，适合注重格调的您',
    'B00006J0F5': 'Ray-Ban经典飞行员墨镜，金色镜框设计，经典不过时的轻奢配饰',
    'B00006J0F6': 'UGG经典羊皮靴，澳洲羊皮内衬柔软舒适，品质与时尚兼具',
    'B00006J0FB': 'Dr. Martens 1460经典靴款，英国手工制作，标志性黄色缝线，品质出众',
    'B00006J0F7': 'New Balance 574经典跑鞋，品质做工扎实，与您轻奢审美部分契合',
    'B00006J0F4': 'Adidas Ultraboost跑鞋，运动科技出色，但品牌定位与轻奢风格有差异',
    'B00006J0F2': 'Nike Air Force 1经典款，百搭常青款，但大众化定位不太符合轻奢收藏偏好',
    'B00006J0F8': 'Converse帆布鞋，经典休闲款，价格亲民但与轻奢定位不太匹配',
    'B00006J0F0': 'Champion基础T恤，日常款性价比高，但品牌调性与您轻奢偏好差距较大',
    'B00006J0F1': 'Levi\'s 501牛仔裤，经典款型，大众化定位与轻奢收藏方向不太一致',
    default: '该产品的品质与设计风格与您轻奢收藏家的审美偏好高度一致'
  },
  sneaker_collector: {
    'B00006J0F2': 'Nike Air Force 1经典常青款，Air气垫舒适，白色百搭，球鞋收藏入门必备',
    'B00006J0F4': 'Adidas Ultraboost旗舰跑鞋，Boost科技回弹出色，运动与潮流兼备',
    'B00006J0F8': 'Converse Chuck Taylor帆布鞋经典鼻祖，百搭款型，潮鞋收藏不可或缺',
    'B00006J0F7': 'New Balance 574经典跑鞋，复古配色丰富，美产做工精良，球鞋爱好者必收',
    'B00006J0FA': 'Vans Old Skool经典侧边条纹滑板鞋，街头文化代表款',
    'B00006J0F5': 'Ray-Ban墨镜，非鞋类产品但品质出众，可作为搭配单品',
    'B00006J0F3': 'The North Face户外系列，非鞋类产品，与球鞋收藏关联度有限',
    'B00006J0F9': 'Gucci手袋，奢侈品定位，与您潮鞋收藏的运动潮流风格不太一致',
    'B00006J0F6': 'UGG羊皮靴，舒适保暖但非运动鞋类别',
    'B00006J0FB': 'Dr. Martens靴款，工装风格与运动球鞋审美有差异',
    'B00006J0F0': 'Champion T恤，非鞋类产品，与球鞋收藏主题不相关',
    'B00006J0F1': 'Levi\'s牛仔裤，非鞋类产品，与球鞋收藏不太匹配',
    default: '这款鞋的设计与品质符合您潮鞋收藏家的品味'
  },
  women_fashion: {
    'B00006J0F9': 'Gucci GG Marmont手袋，经典双G标志，真皮质感出众，女性时尚穿搭的点睛之笔',
    'B00006J0F3': 'The North Face女款羽绒服，700蓬鹅绒轻盈保暖，冬季时尚与实用兼备',
    'B00006J0F6': 'UGG经典迷你靴，羊皮内衬柔软舒适，冬季保暖又时尚的百搭单品',
    'B00006J0FB': 'Dr. Martens 1460经典靴款，标志性黄色缝线，酷飒风格穿搭必备',
    'B00006J0F5': 'Ray-Ban飞行员墨镜，金色镜框设计，提升整体造型的时尚配饰',
    'B00006J0F7': 'New Balance 574跑鞋，复古风格百搭，女性休闲穿搭好选择',
    'B00006J0F4': 'Adidas Ultraboost运动鞋，运动时尚兼具，适合运动风穿搭',
    'B00006J0F2': 'Nike Air Force 1经典款，白色百搭，日常穿搭基础款',
    'B00006J0F8': 'Converse帆布鞋，休闲百搭但款式较为基础',
    'B00006J0F0': 'Champion基础T恤，日常款但设计较为简约',
    'B00006J0F1': 'Levi\'s 501牛仔裤，经典款型但非女装专属设计',
    default: '这款单品的风格与您女装穿搭师的审美高度匹配'
  },
  sports_active: {
    'B00006J0F4': 'Adidas Ultraboost旗舰跑鞋，Boost缓震科技，运动性能出色，训练跑步首选',
    'B00006J0F2': 'Nike Air Force 1经典运动鞋，Air气垫舒适耐穿，运动休闲两相宜',
    'B00006J0F8': 'Converse帆布鞋轻便舒适，适合日常运动穿搭和热身活动',
    'B00006J0F7': 'New Balance 574经典跑鞋，稳定支撑适合日常训练',
    'B00006J0FA': 'Vans Old Skool滑板鞋，轻便灵活适合轻度运动',
    'B00006J0F5': 'Ray-Ban运动墨镜，户外运动防晒好搭档',
    'B00006J0F3': 'The North Face户外运动系列，功能性面料适合户外运动',
    'B00006J0F9': 'Gucci手袋，奢侈品定位与运动场景不太搭配',
    'B00006J0F6': 'UGG羊皮靴，保暖舒适但非运动鞋类别',
    'B00006J0FB': 'Dr. Martens靴款，工装风格偏重，不适合运动场景',
    'B00006J0F0': 'Champion纯棉T恤，运动面料吸汗透气，基础训练穿搭',
    'B00006J0F1': 'Levi\'s牛仔裤，非运动服饰，与运动搭配不太合适',
    default: '这款产品的运动属性与您高活运动迷的需求高度匹配'
  },
  amazon_shopper: {
    'B00006J0F0': 'Champion经典纯棉T恤，百搭日常款，好评如潮，购物达人必入的基础款',
    'B00006J0F1': 'Levi\'s 501经典牛仔裤，直筒版型修身有型，衣橱必备的经典单品',
    'B00006J0F5': 'Ray-Ban经典飞行员墨镜，品质出众价格合理，性价比高的时尚配饰',
    'B00006J0F2': 'Nike Air Force 1经典款，百搭耐穿，好评不断的热门单品',
    'B00006J0F4': 'Adidas Ultraboost跑鞋，运动科技出色，品质与口碑兼具',
    'B00006J0F7': 'New Balance 574经典跑鞋，做工扎实穿着舒适',
    'B00006J0F8': 'Converse帆布鞋经典款，价格亲民百搭实用',
    'B00006J0F3': 'The North Face户外系列，品质好但价格偏高',
    'B00006J0F9': 'Gucci手袋，奢侈品定位价格较高',
    'B00006J0F6': 'UGG羊皮靴，舒适保暖但季节性较强',
    'B00006J0FB': 'Dr. Martens靴款，风格较为特定',
    'B00006J0FA': 'Vans滑板鞋，小众风格受众有限',
    default: '这款产品性价比高，款式经典，非常适合日常穿搭'
  },
  geek_new: {
    default: '系统正在学习您的偏好，该内容已基于基础协同过滤信号推荐'
  },
  niche_explorer: {
    'ML-010': '黑袍纠察队影视剪辑，小众美剧内容，独特视角满足您小众探索者的猎奇心理',
    'ML-004': '游戏角色装扮展示，非主流创意内容，符合您探索小众领域的偏好',
    'ML-006': '音乐才艺展示，独立创作者的小众表演，独特风格值得关注',
    'ML-009': '咸鱼哥幽默日常，草根创作风格真实有趣，小众但有特色',
    'ML-001': '古龙歌漫画二创，二次元同人创作，小众文化圈的内容',
    'ML-007': '北境家族动画片段，独立动画作品，小众动画爱好者的发现',
    'ML-003': '搞笑神反转，创意剧情设计独特',
    'ML-005': '生活剧情内容，真实生活向的小众叙事',
    'ML-002': '美食制作内容，家常烹饪的小众菜谱',
    'ML-008': '美食分享日常，真实朴素的生活记录',
    default: '该内容的小众特质与您小众探索者的独特品味相契合'
  },
  trend_chaser: {
    'ML-003': '搞笑神反转内容，当前短视频平台热门趋势，紧跟潮流必看',
    'ML-009': '咸鱼哥系列，近期爆火的搞笑IP，潮流追踪者不可错过',
    'ML-001': '古龙歌漫画二创，二次元圈热门话题，潮流前线内容',
    'ML-005': '生活剧情短视频，社交媒体热议的生活向内容',
    'ML-007': '热血冒险动画，当前热门动画推荐趋势',
    'ML-010': '黑袍纠察队影视剪辑，美剧热度持续走高',
    'ML-004': '游戏装扮内容，游戏圈流行趋势',
    'ML-006': '音乐才艺展示，音乐类短视频热门内容',
    'ML-002': '美食制作内容，美食类视频的流行趋势',
    'ML-008': '美食分享日常，生活分享类内容的热门方向',
    default: '该内容的潮流属性与您潮流追踪者的敏锐嗅觉相匹配'
  }
}

const TAG_REASON_MAP = {
  '美食': '该内容涉及美食领域，与您标注的兴趣标签「美食」直接相关',
  '烹饪': '该内容包含烹饪制作过程，契合您对烹饪内容的兴趣',
  '运动': '该内容具有运动属性，与您关注的运动标签匹配',
  '二次元': '该内容为二次元风格，与您标注的二次元兴趣高度吻合',
  '动漫': '该内容包含动漫元素，符合您对动漫内容的偏好',
  '游戏': '该内容涉及游戏领域，与您标注的游戏兴趣相关',
  '搞笑': '该内容风格轻松幽默，适合您偏好的娱乐内容',
  '音乐': '该内容为音乐才艺展示，与您关注的音乐标签匹配',
  '影视': '该内容为影视剪辑，契合您对影视内容的兴趣',
  '生活': '该内容为生活向分享，与您标注的生活兴趣相关',
  '时尚': '该内容涉及时尚领域，与您关注的时尚标签匹配',
  '科技': '该内容具有科技属性，契合您对科技内容的兴趣',
  '户外': '该内容为户外场景，与您标注的户外兴趣相关',
  '旅行': '该内容涉及旅行分享，符合您对旅行内容的偏好',
  '美食探店': '该内容为美食探店类，与您标注的探店兴趣直接匹配',
  '女装': '该内容涉及女装穿搭，与您关注的女装标签相关',
  '穿搭': '该内容包含穿搭元素，契合您对时尚穿搭的兴趣',
  '运动鞋': '该内容为运动鞋品类，与您标注的运动兴趣匹配',
  '潮牌': '该内容涉及潮流品牌，符合您对潮牌内容的偏好',
  '穿搭': '该内容为穿搭相关内容，与您标注的时尚兴趣契合',
  'Men': '该产品为男装品类，与您标注的男性穿搭兴趣相关',
  'Women': '该产品为女装品类，与您标注的女性穿搭兴趣相关',
  'Clothing': '该产品为服装品类，与您标注的穿搭兴趣直接匹配',
  'Shoes': '该产品为鞋类品类，与您标注的鞋履兴趣相关',
  'T-Shirts': '该产品为T恤品类，与您标注的日常穿搭兴趣契合',
  'Jeans': '该产品为牛仔裤品类，与您标注的休闲穿搭兴趣匹配',
  'Jackets': '该产品为外套品类，与您标注的服装兴趣相关',
  'Handbags': '该产品为手袋品类，与您标注的配饰兴趣契合',
  'Boots': '该产品为靴款品类，与您标注的鞋履兴趣匹配',
  'Sneakers': '该产品为运动鞋品类，与您标注的运动穿搭兴趣相关',
  'Sunglasses': '该产品为墨镜品类，与您标注的配饰兴趣契合',
  'Sportswear': '该产品为运动服饰，与您标注的运动兴趣直接匹配',
  'Outdoor': '该产品为户外品类，与您标注的户外兴趣相关'
}

const toRecommendation = (item, session, rank, originalRank, allScored) => {
  const allUserTags = [...session.tags, ...session.persona.word_cloud]
  const matched = item.tags.filter((t) => allUserTags.includes(t))
  const tags = matched.length ? matched.slice(0, 2) : item.tags.slice(0, 2)
  const score = Number((0.65 + Math.random() * 0.29).toFixed(3))

  const personaName = session.persona.name
  const reasons = PERSONA_REASONS[session.persona_type] || PERSONA_REASONS.geek_new
  let itemReason = reasons[item.item_id] || reasons.default

  if (session.persona_type === 'geek_new' && matched.length > 0) {
    const tagReasons = matched.map((t) => TAG_REASON_MAP[t]).filter(Boolean)
    if (tagReasons.length > 0) {
      itemReason = tagReasons[0]
      if (tagReasons.length > 1) {
        itemReason += `，同时${tagReasons[1]}`
      }
    }
  }

  let rankingHint = ""
  if (rank === 1) {
    rankingHint = `综合得分最高，视觉特征与偏好高度契合。`
  } else if (rank <= 3) {
    rankingHint = `视觉和文本特征与兴趣标签匹配度高。`
  } else {
    rankingHint = `视觉特征与兴趣有部分匹配。`
  }

  const llm_reasoning_text = `${itemReason}。${rankingHint}`

  return {
    item_id: item.item_id,
    metadata: {
      title: item.title,
      img_url: item.img_url,
      video_path: item.video_path
    },
    score,
    logic_badge: {
      dominant: dominantModality(item.modality),
      percent: Math.round(Math.max(...Object.values(item.modality)) * 100)
    },
    llm_reasoning_text,
    white_box_metrics: {
      lightgcn_confidence_score: score,
      lightgcn_original_rank: originalRank,
      vlm_reranked_rank: rank,
      ismg_modality_weights: item.modality,
      attribution_matched_tags: tags,
      graph_path: buildGraphPath(item, session),
      reasoning_evidence: [
        { source: 'persona', text: `${personaName}: ${tags[0] || item.tags[0]}` },
        { source: 'item', text: item.tags[0] },
        { source: 'llm', text: `${dominantModality(item.modality)}主导` }
      ]
    }
  }
}

export const mockService = {
  async getRandomRecommendations({ scene }) {
    await delay(200)
    const items = shuffleArray(sceneItems(scene)).slice(0, 8)
    const recommendations = items.map(toSimpleRecommendation)
    return {
      status: 'success',
      recommendations
    }
  },

  async getCandidates({ session_id, scene }) {
    await delay(300)
    const session = sessions.get(session_id)
    if (!session) {
      return { status: 'error', candidates: [] }
    }

    const items = shuffleArray(sceneItems(scene))
    const scored = items.map((item) => ({ item, score: scoreItem(item, session, scene) }))
    scored.sort((a, b) => b.score - a.score)

    const candidates = scored.slice(0, 12).map(({ item }) => toSimpleRecommendation(item))
    return {
      status: 'success',
      candidates
    }
  },

  async initPersona({ persona_type, tags }) {
    await delay(260)
    const persona = PERSONA_TEMPLATES[persona_type] || PERSONA_TEMPLATES.geek_new
    const session_id = uid()

    const session = {
      id: session_id,
      persona_type,
      persona,
      tags,
      history: [],
      feedback: []
    }
    sessions.set(session_id, session)

    return {
      status: 'success',
      session_id,
      profile_text: profileTextOf(persona, tags),
      persona_panel: {
        name: persona.name,
        interests: persona.interests,
        word_cloud: persona.word_cloud,
        scene_hint: 'Mock offline demo'
      }
    }
  },

  async interact({ session_id, item_id }) {
    await delay(120)
    const session = sessions.get(session_id)
    if (!session) {
      return { status: 'error' }
    }

    session.history.push(item_id)
    if (session.history.length > 30) {
      session.history = session.history.slice(-30)
    }

    return {
      status: 'success',
      recent_history: session.history.slice(-8),
      edge_gain: Number((0.08 + Math.min(session.history.length * 0.01, 0.15)).toFixed(3))
    }
  },

  async triggerRecall({ session_id, scene }) {
    await delay(420)
    const session = sessions.get(session_id)
    if (!session) {
      return { status: 'error', top_50_ids: [] }
    }

    const items = shuffleArray(sceneItems(scene))
    const ranked = items.map((item) => ({ id: item.item_id, score: scoreItem(item, session, scene) }))
      .sort((a, b) => b.score - a.score)

    return {
      status: 'success',
      top_50_ids: ranked.map((x) => x.id).slice(0, 50),
      recall_metrics: {
        latency_ms: Math.round(78 + Math.random() * 52),
        coverage: Number((0.82 + Math.random() * 0.14).toFixed(3)),
        personalized_share: Number((0.6 + Math.random() * 0.22).toFixed(3))
      }
    }
  },

  async getRecommendations({ session_id, scene }) {
    await delay(760)
    const session = sessions.get(session_id)
    if (!session) {
      return { status: 'error', recommendations: [] }
    }

    const items = shuffleArray(sceneItems(scene))
    const scored = items.map((item) => ({ item, score: scoreItem(item, session, scene) }))
      .sort((a, b) => b.score - a.score)

    const recommendations = scored.slice(0, 8).map(({ item }, idx) => {
      const originalRank = idx + 1 + Math.floor(Math.random() * 20)
      return toRecommendation(item, session, idx + 1, originalRank, scored)
    })

    return {
      status: 'success',
      scene,
      recommendations,
      dashboard_metrics: {
        recommended_items: recommendations.length,
        personalized_ratio: Number((0.64 + Math.random() * 0.18).toFixed(3)),
        fallback_ratio: Number((Math.random() * 0.06).toFixed(3)),
        catalog_usage: Number((recommendations.length / Math.max(items.length, 1)).toFixed(3)),
        ai_rerank_applied: true
      }
    }
  },

  async itemUpload({ scene, title }) {
    await delay(1000)

    // 新品数据池 - 根据场景选择不同的新品
    const newProducts = {
      microlens: [
        { title: '赛博朋克风机械键盘开箱 # 科技 # 数码', tags: ['科技', '数码', '赛博朋克'], summary: '全新RGB机械键盘，手感超棒', img_url: '/microlens/4.jpg' },
        { title: '城市露营装备分享 # 户外 # 生活', tags: ['户外', '露营', '生活'], summary: '轻量化露营装备推荐', img_url: '/microlens/8.jpg' },
        { title: '二次元手办开箱合集 # 动漫 # 收藏', tags: ['二次元', '动漫', '收藏'], summary: '最新手办开箱评测', img_url: '/microlens/7.jpg' }
      ],
      amazon: [
        { title: 'Nike Air Max 90 新配色', tags: ['运动鞋', 'Nike', '新品'], summary: '经典鞋款新配色上市', img_url: '/amazon/B00006J0F2.jpg', brand: 'Nike', price: '$120.00' },
        { title: 'Zara 网格针织衫', tags: ['女装', 'Zara', '时尚'], summary: '时尚网格设计，透气舒适', img_url: '/amazon/B00006J0F0.jpg', brand: 'Zara', price: '$49.90' },
        { title: 'Apple AirPods Max 保护套', tags: ['配件', 'Apple', '保护套'], summary: '硅胶材质，精准适配', img_url: '/amazon/B00006J0F9.jpg', brand: 'Apple', price: '$29.99' }
      ]
    }

    const pool = newProducts[scene] || newProducts.microlens
    const product = { ...pool[uploadedByScene[scene].length % pool.length] }
    if (title) product.title = title
    const item_id = `UP-${scene.toUpperCase()}-${uploadedByScene[scene].length + 1}`

    const newItem = {
      item_id,
      ...product,
      modality: { vision: 0.85, text: 0.10, audio: 0.05 },
      reason: '新品上架，内容新颖，与您的偏好匹配。',
      isNew: true  // 标记为新品
    }
    uploadedByScene[scene].push(newItem)

    return {
      status: 'success',
      inserted_item: item_id,
      inserted_item_data: newItem,
      ismg_simulated_weights: newItem.modality,
      extracted_tags: newItem.tags
    }
  },

  async rlhfFeedback({ session_id, item_id, signal }) {
    await delay(90)
    const session = sessions.get(session_id)
    if (!session) {
      return { status: 'error' }
    }

    session.feedback.push({ item_id, signal, ts: Date.now() })
    return { status: 'success' }
  }
}
