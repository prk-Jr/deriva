import type { Theme } from 'vitepress'
import DefaultTheme from 'vitepress/theme'
import Layout from './Layout.vue'
import CourseRoadmap from './components/CourseRoadmap.vue'
import DerivativeExplorer from './components/DerivativeExplorer.vue'
import LearningProgress from './components/LearningProgress.vue'
import LessonMeta from './components/LessonMeta.vue'
import BackpropagationAnimator from './components/BackpropagationAnimator.vue'
import ComputationalGraphInspector from './components/ComputationalGraphInspector.vue'
import CpuGpuExecutionInspector from './components/CpuGpuExecutionInspector.vue'
import GradientExplorer from './components/GradientExplorer.vue'
import NeuralNetworkPlayground from './components/NeuralNetworkPlayground.vue'
import TensorExplorer from './components/TensorExplorer.vue'
import './style.css'
import './components/lab.css'

export default {
  extends: DefaultTheme,
  Layout,
  enhanceApp({ app }) {
    app.component('CourseRoadmap', CourseRoadmap)
    app.component('DerivativeExplorer', DerivativeExplorer)
    app.component('LearningProgress', LearningProgress)
    app.component('BackpropagationAnimator', BackpropagationAnimator)
    app.component('ComputationalGraphInspector', ComputationalGraphInspector)
    app.component('CpuGpuExecutionInspector', CpuGpuExecutionInspector)
    app.component('GradientExplorer', GradientExplorer)
    app.component('NeuralNetworkPlayground', NeuralNetworkPlayground)
    app.component('TensorExplorer', TensorExplorer)
    app.component('LessonMeta', LessonMeta)
  },
} satisfies Theme
