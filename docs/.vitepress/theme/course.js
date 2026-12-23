import { sections as topics, labs as experiments } from './catalog.js'
import { data as lessons } from './lessons.data.js'

// Keep each independently deployable set of lessons self-contained.
export const sections = topics.filter(s => s.id === 'practice' || lessons.some(l => s.id === l.section))
export const labs = experiments.filter(item => lessons.some(l => item.article === l.id))
export const level = lesson => lesson.level || '入门'
