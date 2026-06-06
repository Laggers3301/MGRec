import { createApp } from 'vue'
import './style.css'
import App from './App.vue'
import * as echarts from 'echarts/core';
import { PieChart, GraphChart, RadarChart, BarChart, LineChart } from 'echarts/charts';
import { TitleComponent, TooltipComponent, LegendComponent, GridComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import VChart from 'vue-echarts';

echarts.use([
    TitleComponent,
    TooltipComponent,
    LegendComponent,
    GridComponent,
    PieChart,
    GraphChart,
    RadarChart,
    BarChart,
    LineChart,
    CanvasRenderer
]);

const app = createApp(App)
app.component('v-chart', VChart)
app.mount('#app')
