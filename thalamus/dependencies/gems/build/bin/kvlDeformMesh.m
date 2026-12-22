function varargout = kvlDeformMesh( varargin )
%
%

numberOfOutputs = 1;
if nargout > numberOfOutputs
  error( 'Too many outputs requested' )
end

output = cell( 1, numberOfOutputs );
[ output{:} ] = kvlGEMSMatlab( 'DeformMesh', varargin{:} );

for i = 1 : nargout
  varargout{ i } = output{ i };
end
