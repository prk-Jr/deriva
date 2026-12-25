import type { Theme } from 'vitepress'
import { defineAsyncComponent } from 'vue'
import DefaultTheme from 'vitepress/theme'
import Layout from './Layout.vue'
import CourseRoadmap from './components/CourseRoadmap.vue'
import LearningProgress from './components/LearningProgress.vue'
import LessonMeta from './components/LessonMeta.vue'
import './style.css'
import './components/lab.css'

export default {
  extends: DefaultTheme,
  Layout,
  enhanceApp({ app }) {
    app.component('CourseRoadmap', CourseRoadmap)
    app.component('LearningProgress', LearningProgress)
    // The instruments appear on a few pages only. Async components put each
    // in its own chunk, loaded when a page uses it, instead of in the theme
    // bundle every page downloads. Pages are still rendered at build time.
    app.component('DerivativeExplorer', defineAsyncComponent(() => import('./components/DerivativeExplorer.vue')))
    app.component('BackpropagationAnimator', defineAsyncComponent(() => import('./components/BackpropagationAnimator.vue')))
    app.component('ComputationalGraphInspector', defineAsyncComponent(() => import('./components/ComputationalGraphInspector.vue')))
    app.component('CpuGpuExecutionInspector', defineAsyncComponent(() => import('./components/CpuGpuExecutionInspector.vue')))
    app.component('GradientExplorer', defineAsyncComponent(() => import('./components/GradientExplorer.vue')))
    app.component('NeuralNetworkPlayground', defineAsyncComponent(() => import('./components/NeuralNetworkPlayground.vue')))
    app.component('TensorExplorer', defineAsyncComponent(() => import('./components/TensorExplorer.vue')))
    app.component('LessonMeta', LessonMeta)
  },
} satisfies Theme
