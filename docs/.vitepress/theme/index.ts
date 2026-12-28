import type { Theme } from 'vitepress'
import { useRoute } from 'vitepress'
import { defineAsyncComponent, nextTick, onMounted, watch } from 'vue'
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
    app.component('ConvolutionExplorer', defineAsyncComponent(() => import('./components/ConvolutionExplorer.vue')))
    app.component('AttentionExplorer', defineAsyncComponent(() => import('./components/AttentionExplorer.vue')))
    app.component('TensorExplorer', defineAsyncComponent(() => import('./components/TensorExplorer.vue')))
    app.component('LessonMeta', LessonMeta)
  },
  setup() {
    // Inline maths wider than the screen scrolls on its own (style.css). A
    // keyboard user can scroll it only if it can take focus, so the equations
    // that actually overflow get tabindex 0, and only those.
    const route = useRoute()
    const mark = (): void => {
      for (const el of document.querySelectorAll<HTMLElement>('.vp-doc mjx-container:not([display="true"])')) {
        if (el.scrollWidth > el.clientWidth) el.setAttribute('tabindex', '0')
        else el.removeAttribute('tabindex')
      }
    }
    onMounted(() => {
      mark()
      window.addEventListener('resize', mark)
    })
    watch(
      () => route.path,
      () => nextTick(mark),
    )
  },
} satisfies Theme
