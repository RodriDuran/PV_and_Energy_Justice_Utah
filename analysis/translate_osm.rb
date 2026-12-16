# Translate an OpenStudio model (in.osm) to an EnergyPlus input file (in.idf).
# Usage: openstudio translate_osm.rb in.osm in.idf
# It is the same forward translation that OpenStudio-HPXML performs before it
# simulates, so the model is the one of a full run without the simulation.
require 'openstudio'

model = OpenStudio::Model::Model.load(OpenStudio::Path.new(ARGV[0])).get
translator = OpenStudio::EnergyPlus::ForwardTranslator.new
workspace = translator.translateModel(model)
workspace.save(OpenStudio::Path.new(ARGV[1]), true)
